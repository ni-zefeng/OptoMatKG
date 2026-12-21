"""将 structured_output JSON 扁平化为可计数的实体 / 关系条目。"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def _norm(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = s.replace("⁻", "-").replace("−", "-").replace("–", "-")
    return s


def _num_key(value: str) -> str:
    if not value:
        return ""
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(value).replace(",", ""))
    return m.group(0) if m else _norm(str(value))


@dataclass
class ExtractionItem:
    category: str          # material | material_property | characterization | performance | relation
    system: str
    subject: str = ""
    predicate: str = ""
    object: str = ""
    value: str = ""
    unit: str = ""
    source: str = ""
    item_key: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _make_key(*parts: str) -> str:
    raw = "||".join(_norm(p) for p in parts if p is not None)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:16]


def compute_item_key(item: dict) -> str:
    """与 flatten_structured_output 一致的 item_key 规则（pred / gold 必须共用）。"""
    cat = str(item.get("category") or "")
    system = str(item.get("system") or "")
    subject = str(item.get("subject") or "")
    pred = str(item.get("predicate") or "")
    obj = str(item.get("object") or "")
    val = str(item.get("value") or "")
    unit = str(item.get("unit") or "")
    if cat == "material":
        return _make_key("mat", system, obj)
    if cat == "material_property":
        return _make_key("prop", system, subject, obj, _num_key(val), unit)
    if cat == "characterization":
        return _make_key("char", system, obj, _num_key(val), unit)
    if cat == "performance":
        return _make_key("perf", system, obj, _num_key(val), unit)
    if cat == "relation":
        return _make_key("rel", system, pred, obj)
    return _make_key(cat, system, subject, pred, obj, val, unit)


def _prop_items(system: str, material: str, prop: dict) -> List[ExtractionItem]:
    name = prop.get("name") or ""
    value = str(prop.get("value") or "").strip()
    unit = str(prop.get("unit") or "").strip()
    src = str(prop.get("source") or prop.get("remark") or "").strip()
    return [
        ExtractionItem(
            category="material_property",
            system=system,
            subject=material,
            predicate="HAS_PROPERTY",
            object=name,
            value=value,
            unit=unit,
            source=src,
            item_key=_make_key("prop", system, material, name, _num_key(value), unit),
        )
    ]


def flatten_structured_output(data: dict) -> List[ExtractionItem]:
    """从抽取 JSON 的 content.structured_output 生成条目列表。"""
    root = data.get("content", data)
    if "structured_output" in root:
        so = root["structured_output"]
    elif "content" in data and isinstance(data["content"], dict):
        so = data["content"].get("structured_output", data["content"])
    else:
        so = root

    items: List[ExtractionItem] = []
    systems = so.get("investigated_systems") or []

    for sys in systems:
        system = str(sys.get("original_system_name") or sys.get("system_name") or "unknown")
        for comp in sys.get("components") or []:
            mat = str(comp.get("material_name") or "").strip()
            if not mat:
                continue
            items.append(
                ExtractionItem(
                    category="material",
                    system=system,
                    subject=system,
                    predicate="CONSISTS_OF",
                    object=mat,
                    source=str(comp.get("mp_id") or ""),
                    item_key=_make_key("mat", system, mat),
                )
            )
            for prop in comp.get("properties") or []:
                items.extend(_prop_items(system, mat, prop))

        for ch in sys.get("system_characterization") or []:
            name = str(ch.get("name") or "")
            val = str(ch.get("value") or ch.get("value_text") or "").strip()
            unit = str(ch.get("unit") or "").strip()
            items.append(
                ExtractionItem(
                    category="characterization",
                    system=system,
                    subject=system,
                    predicate="HAS_CHARACTERIZATION",
                    object=name,
                    value=val,
                    unit=unit,
                    source=str(ch.get("source") or ""),
                    item_key=_make_key("char", system, name, _num_key(val), unit),
                )
            )

        for perf in sys.get("performance_metrics") or []:
            name = str(perf.get("name") or "")
            val = str(perf.get("value") or "").strip()
            unit = str(perf.get("unit") or "").strip()
            items.append(
                ExtractionItem(
                    category="performance",
                    system=system,
                    subject=system,
                    predicate="HAS_PERFORMANCE",
                    object=name,
                    value=val,
                    unit=unit,
                    source=str(perf.get("source") or ""),
                    item_key=_make_key("perf", system, name, _num_key(val), unit),
                )
            )

    return items


def load_extraction_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def items_to_jsonl(items: Iterable[ExtractionItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it.to_dict(), ensure_ascii=False) + "\n")


def items_from_jsonl(path: Path) -> List[ExtractionItem]:
    rows: List[ExtractionItem] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        rows.append(ExtractionItem(**d))
    return rows


def dedupe_items(items: List[ExtractionItem], by_key: bool = True) -> List[ExtractionItem]:
    seen: set[str] = set()
    out: List[ExtractionItem] = []
    for it in items:
        k = it.item_key if by_key else json.dumps(it.to_dict(), sort_keys=True)
        if k in seen:
            continue
        seen.add(k)
        out.append(it)
    return out
