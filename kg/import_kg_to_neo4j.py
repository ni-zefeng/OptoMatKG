"""
将 kg_dataset/*.json 导入 Neo4j（py2neo）— 材料研究知识图谱 schema v3（定稿）。

实体（9 类）：
  Study, Process, System, Material, Structure, Property, Performance, Measurement, Characterization

关系（定稿）：
  (Study)-[:HAS_PROCESS]->(Process)
  (Study)-[:HAS_SYSTEM]->(System)
  (Process)-[:ACT_ON]->(System)              # 仅当该文献只有一个体系时
  (System)-[:CONSIST_OF]->(Material)
  (Material)-[:HAS_STRUCTURE]->(Structure)
  (Material)-[:HAS_PROPERTY]->(Property)
  (Structure)-[:DETERMINES]->(Property)       # 同材料共现推断，非严格因果
  (System)-[:HAS_PERFORMANCE]->(Performance)
  (Property|Performance)-[:TESTED_BY]->(Measurement)
  (Measurement)-[:OBTAINED_WITH]->(Characterization)   # Characterization = 表征手段/技术

说明：
  - studyId 为 Crossref DOI（含 /）；JSON 文件名会在导入时还原。
  - 原 system_characterization 中形态/结构类条目 → Structure；其余 → Material 下 Property。
  - Characterization 不再挂 System；仅由 measurement_method 经 Measurement 链入。
  - 默认 WIPE_DATABASE_BEFORE_IMPORT=True，全量重导前请确认 Neo4j 可清空。

清洗：Property/Performance 无数值且无文字描述则跳过；材料黑名单见 kg/material_blacklist.txt。
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from py2neo import Graph
from tqdm import tqdm

WIPE_DATABASE_BEFORE_IMPORT = True

# Material 主键策略（环境变量 KG_MATERIAL_ID_MODE）：
#   global       — matId = "{name}|{mp_id}"，跨文献合并为同一材料节点（材料词典）
#   study_system — matId = "{sys_id}|{name}|{mp_id}"，每篇文献内各体系独立材料实例（默认）
_MATERIAL_ID_MODE = os.getenv("KG_MATERIAL_ID_MODE", "study_system").strip().lower()

# Measurement / Characterization 按方法名全局 slug 合并（表征技术词表）；无局部开关时保持 global。
_MAX_ID_FIELD_LEN = 120
_MAX_DETERMINES_PER_STRUCTURE = 3

_DEFAULT_MATERIAL_BLACKLIST = frozenset({
    "laser beam",
    "laser",
    "plasma",
    "beam",
    "electron beam",
})

_MATERIAL_BLACKLIST_FILE = Path(__file__).resolve().parent / "material_blacklist.txt"

_NUMERIC_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

_STRUCTURE_NAME_HINTS = (
    "morphology",
    "structure",
    "crystal",
    "phase",
    "atomic",
    "cross-section",
    "nanorod",
    "nanostructure",
    "microstructure",
    "lattice",
    "morphological",
    "device structure",
    "cavity",
    "coating",
    "facet",
    "heterojunction",
    "nanotube",
    "nanowire",
    "membrane",
    "stack",
    "layer stack",
)

_STRUCTURE_FORM_HINTS = (
    "nanorod",
    "nanowire",
    "thin film",
    "monolayer",
    "membrane",
    "quantum well",
    "mqw",
    "heterojunction",
    "nanotube",
    "nanosheet",
    "nanoplate",
)

try:
    from kg.doi_normalize import normalize_study_doi
except ImportError:
    from doi_normalize import normalize_study_doi


def _get_graph() -> Graph:
    load_dotenv()
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "")
    return Graph(uri, auth=(user, password))


def _wipe_database_in_batches(
    graph: Graph,
    batch_size: int = 5000,
    *,
    show_progress: bool = True,
) -> int:
    """
    分批 DETACH DELETE，避免单次 MATCH (n) DETACH DELETE n 在百万级图上触发
    dbms.memory.transaction.total.max（如 5.5 GiB）内存溢出。
    """
    if batch_size < 1:
        batch_size = 5000
    total_deleted = 0
    batch_num = 0
    if show_progress:
        print(f"Clearing database in batches (batch_size={batch_size})...")

    while True:
        result = graph.run(
            "MATCH (n) WITH n LIMIT $batch DETACH DELETE n RETURN count(*) AS c",
            batch=batch_size,
        )
        deleted = 0
        try:
            summary = result.summary()
            counters = summary.counters
            deleted = int(getattr(counters, "nodes_deleted", 0) or 0)
            if deleted <= 0:
                # 部分驱动不返回 nodes_deleted，用剩余节点数判断
                left = graph.run("MATCH (n) RETURN count(n) AS c").evaluate() or 0
                if int(left) <= 0:
                    break
                deleted = min(int(left), batch_size)
        except Exception:
            left = graph.run("MATCH (n) RETURN count(n) AS c").evaluate() or 0
            if int(left) <= 0:
                break
            deleted = min(int(left), batch_size)

        if deleted <= 0:
            break
        total_deleted += deleted
        batch_num += 1
        if show_progress:
            print(f"  wipe batch {batch_num}: -{deleted} nodes (cumulative {total_deleted})")

    if show_progress:
        print(f"Cleared database: {total_deleted} node(s) removed in {batch_num} batch(es).")
    return total_deleted


def _ensure_constraints(graph: Graph) -> None:
    stmts = [
        "CREATE CONSTRAINT study_id_unique IF NOT EXISTS FOR (s:Study) REQUIRE s.studyId IS UNIQUE",
        "CREATE CONSTRAINT proc_id_unique IF NOT EXISTS FOR (p:Process) REQUIRE p.procId IS UNIQUE",
        "CREATE CONSTRAINT sys_id_unique IF NOT EXISTS FOR (s:System) REQUIRE s.sysId IS UNIQUE",
        "CREATE CONSTRAINT mat_id_unique IF NOT EXISTS FOR (m:Material) REQUIRE m.matId IS UNIQUE",
        "CREATE CONSTRAINT prop_id_unique IF NOT EXISTS FOR (p:Property) REQUIRE p.propId IS UNIQUE",
        "CREATE CONSTRAINT char_id_unique IF NOT EXISTS FOR (c:Characterization) REQUIRE c.charId IS UNIQUE",
        "CREATE CONSTRAINT perf_id_unique IF NOT EXISTS FOR (p:Performance) REQUIRE p.perfId IS UNIQUE",
        "CREATE CONSTRAINT mea_id_unique IF NOT EXISTS FOR (m:Measurement) REQUIRE m.meaId IS UNIQUE",
        "CREATE CONSTRAINT struct_id_unique IF NOT EXISTS FOR (s:Structure) REQUIRE s.structId IS UNIQUE",
    ]
    for cypher in stmts:
        try:
            graph.run(cypher)
        except Exception:
            pass


def _normalize_mp_id(mp_id: Any) -> str:
    if mp_id is None:
        return ""
    s = mp_id.strip() if isinstance(mp_id, str) else str(mp_id).strip()
    if not s:
        return ""
    if "_" in s:
        return s.split("_", 1)[0]
    return s


def _mat_id(name: str, mp_id: str | None, *, sys_id: str = "") -> str:
    """
    生成 Material.matId。
    study_system：文献内体系级材料实例（默认，避免跨文献误合并）。
    global：跨文献按名称+mp_id 合并。
    """
    n = (name or "").strip()
    m = _normalize_mp_id(mp_id)
    if _MATERIAL_ID_MODE == "global":
        return f"{n}|{m}"
    sid = (sys_id or "").strip()
    return f"{sid}|{n}|{m}" if sid else f"{n}|{m}"


def _safe_id_segment(text: str, *, max_len: int = _MAX_ID_FIELD_LEN) -> str:
    s = re.sub(r"\s+", " ", (text or "").strip())
    if len(s) > max_len:
        return s[: max_len - 3] + "..."
    return s


def _material_name_norm(name: str) -> str:
    return (name or "").strip().lower()


def _normalize_objective(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif item is not None:
                parts.append(str(item).strip())
        return " ".join(parts)
    return str(value).strip()


def _metric_field_empty(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, str):
        return not val.strip()
    if isinstance(val, (list, dict)):
        return len(val) == 0
    return False


def _skip_empty_metric(val: Any, desc_text: Any, *, remark: Any = None, source: Any = None) -> bool:
    return (
        _metric_field_empty(val)
        and _metric_field_empty(desc_text)
        and _metric_field_empty(remark)
        and _metric_field_empty(source)
    )


def _coerce_text(val: Any) -> str | None:
    """Neo4j 文本属性：dict/list 等复杂类型序列化为字符串。"""
    if val is None:
        return None
    if isinstance(val, str):
        s = val.strip()
        return s if s else None
    if isinstance(val, (int, float, bool)):
        return str(val)
    if isinstance(val, list):
        parts: list[str] = []
        for item in val:
            t = _coerce_text(item)
            if t:
                parts.append(t)
        return "; ".join(parts) if parts else None
    if isinstance(val, dict):
        parts: list[str] = []
        for k, v in val.items():
            kt = _coerce_text(k) or str(k)
            vt = _coerce_text(v) or str(v)
            parts.append(f"{kt}: {vt}")
        if parts:
            return "; ".join(parts)
        try:
            return json.dumps(val, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(val)
    s = str(val).strip()
    return s if s else None


def _strip_str(val: Any) -> str | None:
    return _coerce_text(val)


def _try_parse_numeric(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        m = _NUMERIC_RE.search(val.replace("×", "x").replace("−", "-"))
        if m:
            try:
                return float(m.group())
            except ValueError:
                return None
    return None


def _str_list_field(obj: Any, *keys: str) -> list[str]:
    if not isinstance(obj, dict):
        return []
    out: list[str] = []
    for key in keys:
        raw = obj.get(key)
        if raw is None:
            continue
        if isinstance(raw, list):
            for x in raw:
                s = _strip_str(x)
                if s:
                    out.append(s)
        else:
            s = _strip_str(raw)
            if s:
                out.append(s)
    return list(dict.fromkeys(out))


def _sanitize_system_display_name(sys_name: str, original_name: str) -> str:
    """抽取误标时（如 MEA 标成 Photodetector Array），用 originalName 作为可检索的 sysName。"""
    sn = (sys_name or "").strip()
    on = (original_name or "").strip()
    if not on:
        return sn
    if not sn:
        return on
    misleading = ("photodetector array", "photodetector", "solar cell", "photovoltaic cell")
    hints_ok = ("mea", "microelectrode", "electrode", "sensor", "bioelectronic", "inkjet")
    sl, ol = sn.lower(), on.lower()
    if any(m in sl for m in misleading) and any(h in ol for h in hints_ok):
        return on
    return sn


def _parse_system_physical_form(pf: Any) -> dict[str, Any]:
    """从 investigated_systems[].physical_form 解析 System 维度字段。"""
    if not isinstance(pf, dict):
        return {
            "formGeo": [],
            "deviceFunc": [],
            "phase": "",
            "envFeature": [],
            "matClass": [],
        }
    phases = _str_list_field(pf, "physical_phase", "phase")
    return {
        "formGeo": _str_list_field(pf, "material_form_and_geometry", "form_geo"),
        "deviceFunc": _str_list_field(pf, "device_function", "device_func"),
        "phase": phases[0] if len(phases) == 1 else ("; ".join(phases) if phases else ""),
        "envFeature": _str_list_field(pf, "interaction_and_environment", "env_feature"),
        "matClass": _str_list_field(pf, "material_category", "mat_class"),
    }


def _parse_material_physical_form(pf: Any) -> tuple[list[str], str]:
    """返回 (matForm[], matClass)。"""
    if not isinstance(pf, dict):
        return [], ""
    mat_form = _str_list_field(pf, "material_form_and_geometry", "mat_form")
    cats = _str_list_field(pf, "material_category", "mat_class")
    mat_class = cats[0] if cats else ""
    return mat_form, mat_class


def _measurement_id(method_name: str) -> str:
    n = (method_name or "").strip().lower()
    if not n:
        return ""
    slug = re.sub(r"[^a-z0-9]+", "_", n).strip("_")[:100]
    return f"mea|{slug}" if slug else ""


def _merge_measurement(tx: Any, method_name: str | None) -> str | None:
    name = _strip_str(method_name)
    if not name:
        return None
    mea_id = _measurement_id(name)
    if not mea_id:
        return None
    tx.run(
        """
        MERGE (mea:Measurement {meaId: $meaId})
        SET mea.meaName = $meaName
        """,
        meaId=mea_id,
        meaName=name,
    )
    return mea_id


def _link_test_by(tx: Any, metric_node_label: str, metric_id_key: str, metric_id: str, mea_id: str | None) -> None:
    if not mea_id:
        return
    tx.run(
        f"""
        MATCH (x:{metric_node_label} {{{metric_id_key}: $mid}})
        MATCH (mea:Measurement {{meaId: $meaId}})
        MERGE (x)-[:TESTED_BY]->(mea)
        """,
        mid=metric_id,
        meaId=mea_id,
    )


def _characterization_id(technique_name: str) -> str:
    n = (technique_name or "").strip().lower()
    if not n:
        return ""
    slug = re.sub(r"[^a-z0-9]+", "_", n).strip("_")[:100]
    return f"char|{slug}" if slug else ""


def _normalize_technique(method_name: str | None) -> str:
    """Characterization 节点用：取测量方法串的主技术名。"""
    s = _strip_str(method_name) or ""
    if not s:
        return ""
    for sep in (",", ";", "/"):
        if sep in s:
            first = s.split(sep)[0].strip()
            if len(first) >= 2:
                return first
    return s


def _merge_characterization(tx: Any, technique_name: str | None) -> str | None:
    technique = _normalize_technique(technique_name)
    if not technique:
        return None
    char_id = _characterization_id(technique)
    if not char_id:
        return None
    tx.run(
        """
        MERGE (ch:Characterization {charId: $charId})
        SET ch.charName = $charName
        """,
        charId=char_id,
        charName=technique,
    )
    return char_id


def _link_obtained_with(tx: Any, mea_id: str | None, method_name: str | None) -> str | None:
    if not mea_id:
        return None
    char_id = _merge_characterization(tx, method_name)
    if not char_id:
        return None
    tx.run(
        """
        MATCH (mea:Measurement {meaId: $meaId})
        MATCH (ch:Characterization {charId: $charId})
        MERGE (mea)-[:OBTAINED_WITH]->(ch)
        """,
        meaId=mea_id,
        charId=char_id,
    )
    return char_id


def _is_structure_entry(name: str) -> bool:
    n = (name or "").lower()
    return any(h in n for h in _STRUCTURE_NAME_HINTS)


def _structure_slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "").strip()).strip("_")[:60]
    return slug or "structure"


def _merge_structure(
    tx: Any,
    *,
    struct_id: str,
    struct_name: str,
    struct_value: str | None = None,
    desc_text: str | None = None,
    source: str | None = None,
) -> None:
    tx.run(
        """
        MERGE (st:Structure {structId: $structId})
        SET st.structName = $structName,
            st.structValue = $structValue,
            st.descText = $descText,
            st.source = $source
        """,
        structId=struct_id,
        structName=struct_name,
        structValue=struct_value,
        descText=desc_text,
        source=source,
    )


def _link_material_structure(tx: Any, mat_id: str, struct_id: str) -> None:
    tx.run(
        """
        MATCH (m:Material {matId: $matId})
        MATCH (st:Structure {structId: $structId})
        MERGE (m)-[:HAS_STRUCTURE]->(st)
        """,
        matId=mat_id,
        structId=struct_id,
    )


def _link_structure_determines_property(tx: Any, struct_id: str, prop_id: str) -> None:
    tx.run(
        """
        MATCH (st:Structure {structId: $structId})
        MATCH (p:Property {propId: $propId})
        MERGE (st)-[:DETERMINES]->(p)
        """,
        structId=struct_id,
        propId=prop_id,
    )


def _link_metric_measurement(
    tx: Any,
    *,
    metric_node_label: str,
    metric_id_key: str,
    metric_id: str,
    method_name: str | None,
) -> str | None:
    mea_id = _merge_measurement(tx, method_name)
    _link_test_by(tx, metric_node_label, metric_id_key, metric_id, mea_id)
    if mea_id:
        _link_obtained_with(tx, mea_id, method_name)
    return mea_id


def _is_blacklisted_material(name: str, blacklist: frozenset[str]) -> bool:
    if not name or not blacklist:
        return False
    return name.strip().lower() in blacklist


def _is_blacklisted_text(name: str, blacklist: frozenset[str]) -> bool:
    """结构/属性名称若本身为黑名单词则跳过。"""
    if not name or not blacklist:
        return False
    lower = name.strip().lower()
    if lower in blacklist:
        return True
    return any(tok in lower for tok in blacklist if len(tok) >= 4)


def _characterization_blob(*parts: Any) -> str:
    chunks: list[str] = []
    for p in parts:
        if p is None:
            continue
        if isinstance(p, str) and p.strip():
            chunks.append(p.strip())
        elif not isinstance(p, str):
            chunks.append(str(p))
    return " ".join(chunks)


def _resolve_characterization_material(
    *,
    cname: str,
    val: Any,
    desc: Any,
    remark: Any,
    source: Any,
    material_index: list[tuple[str, str]],
) -> str | None:
    """
    为 system_characterization 选择归属 Material。
    material_index: [(matId, matName), ...]
    """
    if not material_index:
        return None
    if len(material_index) == 1:
        return material_index[0][0]

    blob = _characterization_blob(cname, val, desc, remark, source).lower()
    hits: list[tuple[str, str]] = []
    for mid, mname in material_index:
        mn = (mname or "").strip()
        if not mn:
            continue
        token = mn.lower()
        if len(token) >= 3 and token in blob:
            hits.append((mid, mname))
            continue
        # 化学式片段：取首个连续大写片段
        short = re.split(r"[\s,;/]+", mn)[0]
        if len(short) >= 2 and short.lower() in blob:
            hits.append((mid, mname))

    if len(hits) == 1:
        return hits[0][0]
    if len(hits) > 1:
        # 多个命中：取名称最长者（更具体）
        hits.sort(key=lambda x: len(x[1]), reverse=True)
        return hits[0][0]
    return material_index[0][0]


def _structure_property_related(struct_name: str, prop_name: str) -> bool:
    """结构—属性是否值得建 DETERMINES（避免笛卡尔全连接）。"""
    sn = (struct_name or "").lower()
    pn = (prop_name or "").lower()
    if not sn or not pn:
        return False
    if _is_structure_entry(pn) or _is_structure_entry(sn):
        return True
    sn_tokens = set(re.findall(r"[a-z]{4,}", sn))
    pn_tokens = set(re.findall(r"[a-z]{4,}", pn))
    if sn_tokens & pn_tokens:
        return True
    for hint in ("morphology", "crystal", "phase", "lattice", "structure", "morphological"):
        if hint in sn and hint in pn:
            return True
    return False


def _link_structure_determines_pairs(
    tx: Any,
    *,
    struct_entries: list[tuple[str, str]],
    prop_entries: list[tuple[str, str]],
    determines_seen: set[tuple[str, str]],
) -> int:
    """按语义相关性连 Structure→Property，每结构最多 _MAX_DETERMINES_PER_STRUCTURE 条。"""
    created = 0
    for struct_id, struct_name in struct_entries:
        linked = 0
        for prop_id, prop_name in prop_entries:
            if linked >= _MAX_DETERMINES_PER_STRUCTURE:
                break
            if not _structure_property_related(struct_name, prop_name):
                continue
            key = (struct_id, prop_id)
            if key in determines_seen:
                continue
            _link_structure_determines_property(tx, struct_id, prop_id)
            determines_seen.add(key)
            linked += 1
            created += 1
    return created


def load_material_blacklist(
    path: Path | None = None,
    *,
    use_builtin_defaults: bool = True,
) -> frozenset[str]:
    names: set[str] = set()
    if use_builtin_defaults:
        names.update(_DEFAULT_MATERIAL_BLACKLIST)

    paths_to_read: list[Path] = []
    if path is not None:
        paths_to_read.append(path)
    elif _MATERIAL_BLACKLIST_FILE.is_file():
        paths_to_read.append(_MATERIAL_BLACKLIST_FILE)

    for p in paths_to_read:
        if not p.is_file():
            continue
        if p.suffix.lower() == ".json":
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                items = data
            elif isinstance(data, dict):
                items = data.get("materials") or data.get("blacklist") or []
            else:
                items = []
            for item in items:
                if isinstance(item, str) and item.strip():
                    names.add(item.strip().lower())
        else:
            with open(p, encoding="utf-8") as f:
                for line in f:
                    line = line.split("#", 1)[0].strip()
                    if line:
                        names.add(line.lower())
    return frozenset(names)


def _materials_in_process_text(proc_detail: str, known_materials: list[str]) -> list[str]:
    if not proc_detail or not known_materials:
        return []
    t = proc_detail.lower()
    out: list[str] = []
    for name in known_materials:
        if name.lower() in t:
            out.append(name)
    return list(dict.fromkeys(out))


def import_one_file(
    graph: Graph,
    path: Path,
    *,
    material_blacklist: frozenset[str] | None = None,
) -> dict[str, int]:
    bl = material_blacklist or frozenset()
    study_id_file = path.stem
    study_id = normalize_study_doi(study_id_file)
    stats = {
        "studies": 0,
        "processes": 0,
        "systems": 0,
        "materials": 0,
        "structures": 0,
        "properties": 0,
        "characterizations": 0,
        "performances": 0,
        "measurements": 0,
        "determines": 0,
        "act_on": 0,
    }

    with open(path, encoding="utf-8") as f:
        payload = json.load(f)

    structured = payload.get("content", {}).get("structured_output", {})
    study_block = structured.get("study_summary") or {}
    if not isinstance(study_block, dict):
        study_block = {}
    objective = _normalize_objective(study_block.get("objective"))

    tx_study = graph.begin()
    try:
        tx_study.run(
            """
            MERGE (st:Study {studyId: $studyId})
            SET st.objective = $objective,
                st.sourceFile = $sourceFile,
                st.studyIdFile = $studyIdFile
            """,
            studyId=study_id,
            objective=objective,
            sourceFile=str(path.as_posix()),
            studyIdFile=study_id_file,
        )
        stats["studies"] += 1

        synthesis = structured.get("synthesis") or []
        if not isinstance(synthesis, list):
            synthesis = []
        process_ids: list[str] = []
        for step in synthesis:
            if not isinstance(step, dict):
                continue
            order = int(step.get("step_order") or 0)
            pname = _coerce_text(step.get("process_name")) or ""
            details = _coerce_text(step.get("details")) or ""
            proc_id = f"{study_id}|step:{order}|{_safe_id_segment(pname, max_len=80)}"
            process_ids.append(proc_id)
            tx_study.run(
                """
                MERGE (pr:Process {procId: $procId})
                SET pr.stepOrder = $stepOrder,
                    pr.procName = $procName,
                    pr.procDetail = $procDetail
                WITH pr
                MATCH (st:Study {studyId: $studyId})
                MERGE (st)-[:HAS_PROCESS]->(pr)
                """,
                procId=proc_id,
                stepOrder=order,
                procName=pname,
                procDetail=details,
                studyId=study_id,
            )
            stats["processes"] += 1
        graph.commit(tx_study)
    except Exception:
        graph.rollback(tx_study)
        raise

    systems_json = structured.get("investigated_systems") or []
    if not isinstance(systems_json, list):
        systems_json = []
    link_process_to_system = len(systems_json) == 1

    for si, sys in enumerate(systems_json):
        if not isinstance(sys, dict):
            continue
        tx = graph.begin()
        try:
            sys_stats = _import_one_system(
                tx,
                study_id=study_id,
                sys=sys,
                si=si,
                process_ids=process_ids,
                link_process_to_system=link_process_to_system,
                material_blacklist=bl,
            )
            graph.commit(tx)
            for k, v in sys_stats.items():
                stats[k] = stats.get(k, 0) + v
        except Exception:
            graph.rollback(tx)
            raise

    return stats


def _import_one_system(
    tx: Any,
    *,
    study_id: str,
    sys: dict,
    si: int,
    process_ids: list[str],
    link_process_to_system: bool,
    material_blacklist: frozenset[str],
) -> dict[str, int]:
    bl = material_blacklist
    stats = {
        "systems": 0,
        "materials": 0,
        "structures": 0,
        "properties": 0,
        "characterizations": 0,
        "performances": 0,
        "measurements": 0,
        "determines": 0,
        "act_on": 0,
    }
    mea_seen: set[str] = set()
    char_seen: set[str] = set()
    determines_seen: set[tuple[str, str]] = set()

    sys_id = f"{study_id}#sys{si}"
    raw_sys_name = (sys.get("system_name") or "").strip()
    orig_name = (sys.get("original_system_name") or "").strip()
    sys_name = _sanitize_system_display_name(raw_sys_name, orig_name)
    pf_sys = _parse_system_physical_form(sys.get("physical_form"))
    system_mat_classes: list[str] = list(pf_sys["matClass"])

    tx.run(
        """
        MERGE (sy:System {sysId: $sysId})
        SET sy.sysName = $sysName,
            sy.originalName = $originalName,
            sy.formGeo = $formGeo,
            sy.deviceFunc = $deviceFunc,
            sy.phase = $phase,
            sy.envFeature = $envFeature
        WITH sy
        MATCH (st:Study {studyId: $studyId})
        MERGE (st)-[:HAS_SYSTEM]->(sy)
        """,
        sysId=sys_id,
        sysName=sys_name,
        originalName=orig_name,
        formGeo=pf_sys["formGeo"],
        deviceFunc=pf_sys["deviceFunc"],
        phase=pf_sys["phase"],
        envFeature=pf_sys["envFeature"],
        studyId=study_id,
    )
    stats["systems"] += 1

    if link_process_to_system:
        for proc_id in process_ids:
            tx.run(
                """
                MATCH (pr:Process {procId: $procId})
                MATCH (sy:System {sysId: $sysId})
                MERGE (pr)-[:ACT_ON]->(sy)
                """,
                procId=proc_id,
                sysId=sys_id,
            )
            stats["act_on"] += 1

    material_index: list[tuple[str, str]] = []
    struct_by_mat: dict[str, list[tuple[str, str]]] = {}
    prop_by_mat: dict[str, list[tuple[str, str]]] = {}

    def _append_struct(mid: str, struct_id: str, struct_name: str) -> None:
        bucket = struct_by_mat.setdefault(mid, [])
        if not any(sid == struct_id for sid, _ in bucket):
            bucket.append((struct_id, struct_name))

    def _append_prop(mid: str, prop_id: str, prop_name: str) -> None:
        bucket = prop_by_mat.setdefault(mid, [])
        if not any(pid == prop_id for pid, _ in bucket):
            bucket.append((prop_id, prop_name))

    for mi, comp in enumerate(sys.get("components") or []):
        if not isinstance(comp, dict):
            continue
        mname = _coerce_text(comp.get("material_name")) or ""
        if not mname or _is_blacklisted_material(mname, bl):
            continue

        mp_s = _normalize_mp_id(comp.get("mp_id"))
        mid = _mat_id(mname, mp_s or None, sys_id=sys_id)
        mat_form, mat_class = _parse_material_physical_form(comp.get("physical_form"))
        if mat_class and mat_class not in system_mat_classes:
            system_mat_classes.append(mat_class)

        tx.run(
            """
            MERGE (m:Material {matId: $matId})
            SET m.matName = $matName,
                m.mpId = $mpId,
                m.name_norm = $name_norm,
                m.matClass = $matClass,
                m.matForm = $matForm
            WITH m
            MATCH (sy:System {sysId: $sysId})
            MERGE (sy)-[:CONSIST_OF]->(m)
            """,
            matId=mid,
            matName=mname,
            mpId=mp_s or None,
            name_norm=_material_name_norm(mname),
            matClass=mat_class or None,
            matForm=mat_form,
            sysId=sys_id,
        )
        stats["materials"] += 1
        material_index.append((mid, mname))
        struct_by_mat.setdefault(mid, [])
        prop_by_mat.setdefault(mid, [])

        for fi, form_item in enumerate(mat_form):
            if _is_blacklisted_text(form_item, bl):
                continue
            form_lower = form_item.lower()
            if not any(h in form_lower for h in _STRUCTURE_FORM_HINTS):
                continue
            struct_id = f"{sys_id}|m{mi}|form{fi}|{_structure_slug(form_item)}"
            _merge_structure(tx, struct_id=struct_id, struct_name=form_item, source="material_form")
            _link_material_structure(tx, mid, struct_id)
            _append_struct(mid, struct_id, form_item)
            stats["structures"] += 1

        for pi, prop in enumerate(comp.get("properties") or []):
            if not isinstance(prop, dict):
                continue
            pname = _coerce_text(prop.get("name")) or ""
            if not pname or _is_blacklisted_text(pname, bl):
                continue
            val_raw = prop.get("value")
            val = _coerce_text(val_raw)
            desc = _coerce_text(prop.get("value_text"))
            remark = prop.get("remark")
            source = prop.get("source")
            if _skip_empty_metric(val, desc, remark=remark, source=source):
                continue

            safe_pname = _safe_id_segment(pname)
            prop_id = f"{sys_id}|m{mi}|p{pi}|{safe_pname}"
            unit = _strip_str(prop.get("unit"))

            if _is_structure_entry(pname):
                struct_id = f"{sys_id}|m{mi}|p{pi}|struct|{_structure_slug(pname)}"
                _merge_structure(
                    tx,
                    struct_id=struct_id,
                    struct_name=pname,
                    struct_value=val,
                    desc_text=desc,
                    source=_strip_str(source),
                )
                _link_material_structure(tx, mid, struct_id)
                _append_struct(mid, struct_id, pname)
                stats["structures"] += 1
                continue

            tx.run(
                """
                MERGE (p:Property {propId: $propId})
                SET p.propName = $propName,
                    p.propValue = $propValue,
                    p.propValueNumeric = $propValueNumeric,
                    p.unit = $unit,
                    p.descText = $descText,
                    p.remark = $remark,
                    p.source = $source
                WITH p
                MATCH (m:Material {matId: $matId})
                MERGE (m)-[:HAS_PROPERTY]->(p)
                """,
                propId=prop_id,
                propName=pname,
                propValue=val,
                propValueNumeric=_try_parse_numeric(val_raw) or _try_parse_numeric(val),
                unit=unit,
                descText=desc,
                remark=_strip_str(remark),
                source=_strip_str(source),
                matId=mid,
            )
            stats["properties"] += 1
            _append_prop(mid, prop_id, pname)

            mea_id = _link_metric_measurement(
                tx,
                metric_node_label="Property",
                metric_id_key="propId",
                metric_id=prop_id,
                method_name=prop.get("measurement_method"),
            )
            if mea_id and mea_id not in mea_seen:
                mea_seen.add(mea_id)
                stats["measurements"] += 1
            char_id = _characterization_id(_normalize_technique(prop.get("measurement_method")))
            if char_id and char_id not in char_seen:
                char_seen.add(char_id)
                stats["characterizations"] += 1

    if system_mat_classes:
        tx.run(
            "MATCH (sy:System {sysId: $sysId}) SET sy.matClass = $matClass",
            sysId=sys_id,
            matClass=list(dict.fromkeys(system_mat_classes)),
        )

    for ci, ch in enumerate(sys.get("system_characterization") or []):
        if not isinstance(ch, dict):
            continue
        cname = _coerce_text(ch.get("name")) or ""
        if not cname or _is_blacklisted_text(cname, bl):
            continue
        val_raw = ch.get("value")
        val = _coerce_text(val_raw)
        desc = _coerce_text(ch.get("value_text"))
        remark = ch.get("remark")
        source = ch.get("source")
        if _skip_empty_metric(val, desc, remark=remark, source=source):
            continue

        attach_mid = _resolve_characterization_material(
            cname=cname,
            val=val,
            desc=desc,
            remark=remark,
            source=source,
            material_index=material_index,
        )
        if not attach_mid:
            continue

        if _is_structure_entry(cname):
            struct_id = f"{sys_id}|sc{ci}|struct|{_structure_slug(cname)}"
            _merge_structure(
                tx,
                struct_id=struct_id,
                struct_name=cname,
                struct_value=val,
                desc_text=desc,
                source=_strip_str(source),
            )
            _link_material_structure(tx, attach_mid, struct_id)
            _append_struct(attach_mid, struct_id, cname)
            stats["structures"] += 1
            continue

        prop_id = f"{sys_id}|sc{ci}|{_safe_id_segment(cname)}"
        unit = _strip_str(ch.get("unit"))
        tx.run(
            """
            MERGE (p:Property {propId: $propId})
            SET p.propName = $propName,
                p.propValue = $propValue,
                p.propValueNumeric = $propValueNumeric,
                p.unit = $unit,
                p.descText = $descText,
                p.remark = $remark,
                p.source = $source
            WITH p
            MATCH (m:Material {matId: $matId})
            MERGE (m)-[:HAS_PROPERTY]->(p)
            """,
            propId=prop_id,
            propName=cname,
            propValue=val,
            propValueNumeric=_try_parse_numeric(val_raw) or _try_parse_numeric(val),
            unit=unit,
            descText=desc,
            remark=_strip_str(remark),
            source=_strip_str(source),
            matId=attach_mid,
        )
        stats["properties"] += 1
        _append_prop(attach_mid, prop_id, cname)

        mea_id = _link_metric_measurement(
            tx,
            metric_node_label="Property",
            metric_id_key="propId",
            metric_id=prop_id,
            method_name=ch.get("measurement_method"),
        )
        if mea_id and mea_id not in mea_seen:
            mea_seen.add(mea_id)
            stats["measurements"] += 1
        char_id = _characterization_id(_normalize_technique(ch.get("measurement_method")))
        if char_id and char_id not in char_seen:
            char_seen.add(char_id)
            stats["characterizations"] += 1

    for mid, struct_entries in struct_by_mat.items():
        prop_entries = prop_by_mat.get(mid) or []
        stats["determines"] += _link_structure_determines_pairs(
            tx,
            struct_entries=struct_entries,
            prop_entries=prop_entries,
            determines_seen=determines_seen,
        )

    for pi, perf in enumerate(sys.get("performance_metrics") or []):
        if not isinstance(perf, dict):
            continue
        pname = _coerce_text(perf.get("name")) or ""
        if not pname or _is_blacklisted_text(pname, bl):
            continue
        val_raw = perf.get("value")
        val = _coerce_text(val_raw)
        desc = _coerce_text(perf.get("value_text"))
        remark = perf.get("remark")
        source = perf.get("source")
        if _skip_empty_metric(val, desc, remark=remark, source=source):
            continue

        perf_id = f"{sys_id}|pf{pi}|{_safe_id_segment(pname)}"
        unit = _strip_str(perf.get("unit"))
        use_cond = _strip_str(remark)

        tx.run(
            """
            MERGE (p:Performance {perfId: $perfId})
            SET p.perfName = $perfName,
                p.perfValue = $perfValue,
                p.perfValueNumeric = $perfValueNumeric,
                p.unit = $unit,
                p.useCondition = $useCondition,
                p.remark = $remark,
                p.source = $source
            WITH p
            MATCH (sy:System {sysId: $sysId})
            MERGE (sy)-[:HAS_PERFORMANCE]->(p)
            """,
            perfId=perf_id,
            perfName=pname,
            perfValue=val,
            perfValueNumeric=_try_parse_numeric(val_raw) or _try_parse_numeric(val),
            unit=unit,
            useCondition=use_cond,
            remark=use_cond,
            source=_strip_str(source),
            sysId=sys_id,
        )
        stats["performances"] += 1

        mea_id = _link_metric_measurement(
            tx,
            metric_node_label="Performance",
            metric_id_key="perfId",
            metric_id=perf_id,
            method_name=perf.get("measurement_method"),
        )
        if mea_id and mea_id not in mea_seen:
            mea_seen.add(mea_id)
            stats["measurements"] += 1
        char_id = _characterization_id(_normalize_technique(perf.get("measurement_method")))
        if char_id and char_id not in char_seen:
            char_seen.add(char_id)
            stats["characterizations"] += 1

    return stats


def _safe_tqdm_write(msg: str) -> None:
    try:
        tqdm.write(msg)
    except UnicodeEncodeError:
        tqdm.write(msg.encode("ascii", errors="backslashreplace").decode("ascii"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Import kg_dataset JSON into Neo4j (schema v3).")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(r"D:\BaiduNetdiskDownload\16W\光电领域 - 副本\dataset"),
        help="Directory containing *.json",
    )
    parser.add_argument("--limit", type=int, default=0, help="Max JSON files; 0 = all.")
    parser.add_argument("--clear", action="store_true", help="Force wipe before import.")
    parser.add_argument("--no-wipe", action="store_true", help="Incremental import without wipe.")
    parser.add_argument(
        "--wipe-batch-size",
        type=int,
        default=5000,
        help="清库时每批删除的节点数（默认 5000，大图请勿一次 DELETE 全库）。",
    )
    parser.add_argument("--reset", action="store_true", help="Set --limit to 0.")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--material-blacklist-file", type=Path, default=None)
    parser.add_argument("--no-material-blacklist", action="store_true")
    parser.add_argument("--no-default-blacklist", action="store_true")
    args = parser.parse_args()

    if args.reset:
        args.limit = 0

    wipe = (WIPE_DATABASE_BEFORE_IMPORT or args.clear) and not args.no_wipe

    graph = _get_graph()
    if wipe:
        _wipe_database_in_batches(
            graph,
            batch_size=max(int(args.wipe_batch_size), 100),
            show_progress=not args.no_progress,
        )

    _ensure_constraints(graph)

    if args.no_material_blacklist:
        material_blacklist: frozenset[str] = frozenset()
    else:
        bl_path = args.material_blacklist_file
        if bl_path is None and not args.no_default_blacklist:
            material_blacklist = load_material_blacklist(use_builtin_defaults=True)
        elif bl_path is None and args.no_default_blacklist:
            material_blacklist = frozenset()
        else:
            material_blacklist = load_material_blacklist(
                bl_path,
                use_builtin_defaults=not args.no_default_blacklist,
            )
        print(f"Material blacklist: {len(material_blacklist)} entries")

    files = sorted(args.dataset.glob("*.json"))
    if not files:
        raise SystemExit(f"No JSON files under {args.dataset}")

    total: dict[str, int] = {}
    ok_files = 0
    failed_files: list[str] = []

    limit = max(int(args.limit), 0)
    if limit:
        files = files[:limit]

    for fp in tqdm(files, desc="导入 JSON", unit="file", disable=args.no_progress):
        try:
            s = import_one_file(graph, fp, material_blacklist=material_blacklist)
        except Exception as e:
            failed_files.append(f"{fp.name}: {type(e).__name__}: {e}")
            _safe_tqdm_write(f"SKIP {fp.name}: {type(e).__name__}: {e}")
            continue

        ok_files += 1
        for k, v in s.items():
            total[k] = total.get(k, 0) + v
        if args.verbose:
            _safe_tqdm_write(f"OK {fp.name}: {s}")

    print("Done.")
    print(f"Imported files: {ok_files}/{len(files)}")
    if failed_files:
        print(f"Skipped files: {len(failed_files)}")
        for msg in failed_files[:20]:
            print(" -", msg)
    print("Totals:", total)


if __name__ == "__main__":
    main()
