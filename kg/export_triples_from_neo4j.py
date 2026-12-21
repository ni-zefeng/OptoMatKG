#!/usr/bin/env python
"""
从 Neo4j 导出知识图谱三元组（head, relation, tail），支持限量采样。

兼容 test0915$ 旧 schema（Device / Document / HAS_MATERIAL）与 v2 schema（System / Study / CONSIST_OF）。

用法（项目根目录）:
  python kg/export_triples_from_neo4j.py
  python kg/export_triples_from_neo4j.py --limit 500 --output kg/triples_sample.csv
  python kg/export_triples_from_neo4j.py --relation HAS_MATERIAL --limit 200
  python kg/export_triples_from_neo4j.py --study-id 10.1002/adbi.201700136 --format jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from dotenv import load_dotenv

load_dotenv()

from tools.neo4j_kg import _get_graph

# 各标签优先用作业务 ID 的属性
_ID_PROPS_BY_LABEL: dict[str, tuple[str, ...]] = {
    "Study": ("studyId", "doi", "id"),
    "Document": ("docId", "studyId", "doi", "id"),
    "System": ("sysId", "id"),
    "Device": ("devId", "deviceId", "sysId", "id"),
    "Material": ("matId", "mpId", "id"),
    "Property": ("propId", "id"),
    "Performance": ("perfId", "id"),
    "Characterization": ("charId", "id"),
    "Process": ("procId", "id"),
    "Measurement": ("meaId", "id"),
    "Structure": ("structId", "id"),
}

_GENERIC_ID_PROPS = (
    "studyId", "docId", "sysId", "devId", "deviceId", "matId", "mpId",
    "propId", "perfId", "charId", "procId", "meaId", "structId", "id",
)

# 各标签优先用作可读名称的属性
_NAME_PROPS_BY_LABEL: dict[str, tuple[str, ...]] = {
    "Material": ("matName", "material_name", "materialName", "name", "originalName"),
    "Property": ("propName", "prop_name", "name"),
    "Performance": ("perfName", "perf_name", "name"),
    "Characterization": ("charName", "char_name", "name"),
    "Process": ("procName", "proc_name", "processName", "process_name", "name"),
    "Measurement": ("meaName", "mea_name", "measurementName", "measurement_name", "name"),
    "Structure": ("structName", "struct_name", "structureName", "name", "descText", "desc_text"),
    "System": ("originalName", "original_name", "sysName", "system_name", "systemName", "name"),
    "Device": (
        "originalName", "original_name", "deviceName", "device_name",
        "sysName", "system_name", "name",
    ),
    "Study": ("studyId", "doi", "objective"),
    "Document": ("docId", "studyId", "doi", "title", "objective"),
}

_VALUE_PROPS_BY_LABEL: dict[str, tuple[str, ...]] = {
    "Property": ("propValue", "prop_value", "descText", "desc_text", "value", "value_text"),
    "Performance": ("perfValue", "perf_value", "useCondition", "use_condition", "value", "value_text"),
    "Characterization": ("charValue", "char_value", "descText", "desc_text", "value", "value_text"),
    "Structure": ("structValue", "struct_value", "descText", "desc_text", "value", "value_text"),
}

_EXPORT_CYPHER = """
MATCH (h)-[r]->(t)
WHERE ($relation IS NULL OR type(r) = $relation)
  AND ($head_label IS NULL OR $head_label IN labels(h))
  AND ($tail_label IS NULL OR $tail_label IN labels(t))
  AND (
    $study_id IS NULL
    OR coalesce(h.studyId, h.doi, '') = $study_id
    OR coalesce(t.studyId, t.doi, '') = $study_id
    OR EXISTS { MATCH (st:Study {studyId: $study_id})-[]-(h) }
    OR EXISTS { MATCH (st:Study {studyId: $study_id})-[]-(t) }
    OR EXISTS { MATCH (d:Document) WHERE coalesce(d.studyId, d.doi, '') = $study_id MATCH (d)-[]-(h) }
    OR EXISTS { MATCH (d:Document) WHERE coalesce(d.studyId, d.doi, '') = $study_id MATCH (d)-[]-(t) }
  )
WITH h, r, t
LIMIT $limit
RETURN
  labels(h) AS head_labels,
  properties(h) AS head_props,
  id(h) AS head_node_id,
  type(r) AS relation,
  labels(t) AS tail_labels,
  properties(t) AS tail_props,
  id(t) AS tail_node_id
"""

_COUNT_CYPHER = """
MATCH (h)-[r]->(t)
WHERE ($relation IS NULL OR type(r) = $relation)
  AND ($head_label IS NULL OR $head_label IN labels(h))
  AND ($tail_label IS NULL OR $tail_label IN labels(t))
  AND (
    $study_id IS NULL
    OR coalesce(h.studyId, h.doi, '') = $study_id
    OR coalesce(t.studyId, t.doi, '') = $study_id
    OR EXISTS { MATCH (st:Study {studyId: $study_id})-[]-(h) }
    OR EXISTS { MATCH (st:Study {studyId: $study_id})-[]-(t) }
    OR EXISTS { MATCH (d:Document) WHERE coalesce(d.studyId, d.doi, '') = $study_id MATCH (d)-[]-(h) }
    OR EXISTS { MATCH (d:Document) WHERE coalesce(d.studyId, d.doi, '') = $study_id MATCH (d)-[]-(t) }
  )
RETURN count(*) AS total
"""


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="从 Neo4j 导出知识图谱三元组（限量）")
    parser.add_argument("--limit", type=int, default=1000, help="最多导出多少条（默认 1000）")
    parser.add_argument(
        "--output", "-o", type=Path, default=Path("kg/triples_sample.csv"),
        help="输出文件路径（默认 kg/triples_sample.csv）",
    )
    parser.add_argument(
        "--format", "-f", choices=("csv", "tsv", "jsonl"), default=None,
        help="输出格式；默认根据后缀推断",
    )
    parser.add_argument("--relation", type=str, default=None, help="关系类型过滤，如 HAS_MATERIAL")
    parser.add_argument("--head-label", type=str, default=None, help="起点标签，如 Device")
    parser.add_argument("--tail-label", type=str, default=None, help="终点标签，如 Material")
    parser.add_argument("--study-id", type=str, default=None, help="文献 DOI / studyId 过滤")
    parser.add_argument(
        "--with-properties", action="store_true",
        help="额外输出 head_properties / tail_properties 列（JSON）",
    )
    parser.add_argument(
        "--simple", action="store_true",
        help="只输出 subject, predicate, object 三列（最简三元组）",
    )
    parser.add_argument(
        "--probe-labels", action="store_true",
        help="探测各节点标签的属性字段样例后退出（用于排查命名问题）",
    )
    return parser.parse_args()


_PROBE_CYPHER = """
MATCH (n)
WITH labels(n)[0] AS label, n
ORDER BY id(n)
WITH label, collect(n)[0] AS sample
RETURN label, properties(sample) AS props, id(sample) AS node_id
ORDER BY label
"""


def _primary_label(labels: list[str] | None) -> str:
    if not labels:
        return "Node"
    return str(labels[0])


def _first_nonempty(props: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        val = props.get(key)
        if val is None:
            continue
        text = str(val).strip()
        if text:
            return text
    return None


def _entity_id(label: str, props: dict[str, Any], node_id: int) -> str:
    preferred = _ID_PROPS_BY_LABEL.get(label, ())
    found = _first_nonempty(props, preferred)
    if found:
        return found
    found = _first_nonempty(props, _GENERIC_ID_PROPS)
    if found:
        return found
    for key, val in props.items():
        if key.endswith("Id") and val is not None and str(val).strip():
            return str(val).strip()
    return str(node_id)


def _scan_name_like_props(props: dict[str, Any]) -> str | None:
    """扫描 name/Name/title 类字段（兼容旧库 snake_case）。"""
    priority: list[str] = []
    others: list[str] = []
    for key, val in props.items():
        if val is None or not isinstance(val, str):
            continue
        text = val.strip()
        if not text or len(text) > 200:
            continue
        kl = key.lower()
        if kl in {"name", "title", "label"}:
            priority.insert(0, text)
        elif "name" in kl or kl.endswith("title"):
            others.append(text)
    for candidate in priority + others:
        return candidate
    return None


def _entity_name(label: str, props: dict[str, Any], node_id: int) -> str:
    name_keys = _NAME_PROPS_BY_LABEL.get(label, ("name", "title", "label"))
    name = _first_nonempty(props, name_keys)

    value_keys = _VALUE_PROPS_BY_LABEL.get(label, ())
    value = _first_nonempty(props, value_keys) if value_keys else None
    unit = _first_nonempty(props, ("unit",))

    if name and value:
        display = f"{name}: {value}"
        if unit:
            display += f" {unit}"
        return display
    if name:
        if label in {"Study", "Document"} and len(name) > 120:
            return name[:117] + "..."
        return name
    if value:
        display = value
        if unit:
            display += f" {unit}"
        return display

    scanned = _scan_name_like_props(props)
    if scanned:
        return scanned

    # 任意短字符串属性兜底
    skip_keys = {"source", "remark", "studyIdFile", "study_id_file"}
    for key, val in props.items():
        if key in skip_keys or key.endswith("Id") or key.endswith("_id") or key.endswith("Numeric"):
            continue
        if isinstance(val, str) and val.strip():
            text = val.strip()
            if len(text) <= 200:
                return text

    return f"{label}#{node_id}"


def _row_to_triple(row: dict[str, Any], *, with_properties: bool, simple: bool) -> dict[str, Any]:
    head_label = _primary_label(row.get("head_labels"))
    tail_label = _primary_label(row.get("tail_labels"))
    head_props = dict(row.get("head_props") or {})
    tail_props = dict(row.get("tail_props") or {})
    head_node_id = int(row["head_node_id"])
    tail_node_id = int(row["tail_node_id"])

    head_id = _entity_id(head_label, head_props, head_node_id)
    tail_id = _entity_id(tail_label, tail_props, tail_node_id)
    head_name = _entity_name(head_label, head_props, head_node_id)
    tail_name = _entity_name(tail_label, tail_props, tail_node_id)
    relation = row["relation"]

    if simple:
        return {
            "subject": head_name,
            "predicate": relation,
            "object": tail_name,
        }

    item = {
        "head_label": head_label,
        "head_id": head_id,
        "head_name": head_name,
        "relation": relation,
        "tail_label": tail_label,
        "tail_id": tail_id,
        "tail_name": tail_name,
    }
    if with_properties:
        item["head_properties"] = head_props
        item["tail_properties"] = tail_props
    return item


def _infer_format(path: Path, fmt: str | None) -> str:
    if fmt:
        return fmt
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return "jsonl"
    if suffix == ".tsv":
        return "tsv"
    return "csv"


def _fetch_triples(args: argparse.Namespace) -> list[dict[str, Any]]:
    graph = _get_graph()
    params = {
        "limit": max(1, args.limit),
        "relation": args.relation,
        "head_label": args.head_label,
        "tail_label": args.tail_label,
        "study_id": args.study_id,
    }

    total_row = graph.run(_COUNT_CYPHER, parameters=params).data()
    total = int(total_row[0]["total"]) if total_row else 0
    print(f"匹配三元组总数: {total:,}（本次导出上限 {params['limit']:,}）")

    rows = graph.run(_EXPORT_CYPHER, parameters=params).data()
    return [
        _row_to_triple(row, with_properties=args.with_properties, simple=args.simple)
        for row in rows
    ]


def _write_csv(path: Path, rows: list[dict[str, Any]], delimiter: str) -> None:
    if not rows:
        fieldnames = ["subject", "predicate", "object"] if "subject" in (rows[0] if rows else {}) else [
            "head_label", "head_id", "head_name", "relation", "tail_label", "tail_id", "tail_name",
        ]
    else:
        fieldnames = list(rows[0].keys())

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=delimiter)
        writer.writeheader()
        for row in rows:
            out = dict(row)
            for k, v in out.items():
                if isinstance(v, dict):
                    out[k] = json.dumps(v, ensure_ascii=False)
            writer.writerow(out)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _probe_labels() -> int:
    graph = _get_graph()
    rows = graph.run(_PROBE_CYPHER).data()
    print("=== 各标签样例节点属性（每类 1 个）===\n")
    for row in rows:
        label = row["label"] or "Node"
        props = dict(row.get("props") or {})
        node_id = int(row["node_id"])
        print(f"[{label}] node_id={node_id}")
        print(f"  keys: {', '.join(sorted(props.keys())) or '(无属性)'}")
        print(f"  entity_id  -> {_entity_id(label, props, node_id)}")
        print(f"  entity_name-> {_entity_name(label, props, node_id)}")
        print()
    return 0


def main() -> int:
    args = _parse_args()
    if args.probe_labels:
        try:
            return _probe_labels()
        except Exception as e:
            print(f"探测失败: {e}", file=sys.stderr)
            return 1

    fmt = _infer_format(args.output, args.format)

    try:
        triples = _fetch_triples(args)
    except Exception as e:
        print(f"连接或查询 Neo4j 失败: {e}", file=sys.stderr)
        print("请确认 Neo4j 已启动，且 .env 中 NEO4J_URI/USER/PASSWORD 正确。", file=sys.stderr)
        return 1

    if fmt == "jsonl":
        _write_jsonl(args.output, triples)
    elif fmt == "tsv":
        _write_csv(args.output, triples, delimiter="\t")
    else:
        _write_csv(args.output, triples, delimiter=",")

    print(f"已导出 {len(triples):,} 条三元组 -> {args.output.resolve()}")
    if triples:
        print("示例（前 3 条）:")
        for row in triples[:3]:
            if args.simple:
                print(f"  ({row['subject']}) -[{row['predicate']}]-> ({row['object']})")
            else:
                print(
                    f"  ({row['head_label']}){row['head_name']} "
                    f"-[{row['relation']}]-> "
                    f"({row['tail_label']}){row['tail_name']}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
