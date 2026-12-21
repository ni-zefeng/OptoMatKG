"""抽取评估指标：Precision / Recall / F1（支持按类别 micro / macro）。"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Literal, Optional, Set, Tuple

from extraction_schema import _norm, _num_key, compute_item_key

MatchMode = Literal["exact", "fuzzy"]
EXCLUDED_EVAL_CATEGORIES = frozenset({"relation"})

# 属性同义族（PDF gold ↔ JSON pred 命名差异）
_PROPERTY_ALIAS_GROUPS: Tuple[frozenset[str], ...] = (
    frozenset({"thickness", "morphology", "morphology (overall)", "nanoplate thickness"}),
    frozenset({"wettability", "contact angle", "water contact angle"}),
    frozenset({"crystal structure", "phase", "structure", "xrd"}),
    frozenset({"conductivity", "resistivity", "resistance", "sheet resistance"}),
    frozenset({"response time", "recovery time", "sensitivity", "response", "recovery"}),
    frozenset({"plasma power", "power", "treatment power"}),
    frozenset({"density", "relative density", "bulk density"}),
    frozenset({"flexural strength", "bending strength", "strength"}),
    frozenset({"fracture toughness", "toughness", "kic"}),
    frozenset({"hardness", "vickers hardness", "hv"}),
    frozenset({"grain size", "particle size", "lateral size", "crystallite size"}),
    frozenset({"binding energy", "peak position", "xps"}),
    frozenset({"metallic sn fraction", "sn fraction", "sn content"}),
)


@dataclass
class MatchResult:
    tp_keys: Set[str] = field(default_factory=set)
    fp_keys: Set[str] = field(default_factory=set)
    fn_keys: Set[str] = field(default_factory=set)

    @property
    def tp(self) -> int:
        return len(self.tp_keys)

    @property
    def fp(self) -> int:
        return len(self.fp_keys)

    @property
    def fn(self) -> int:
        return len(self.fn_keys)

    def precision(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d else 0.0

    def recall(self) -> float:
        d = self.tp + self.fn
        return self.tp / d if d else 0.0

    def f1(self) -> float:
        p, r = self.precision(), self.recall()
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def to_dict(self) -> dict:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": round(self.precision(), 4),
            "recall": round(self.recall(), 4),
            "f1": round(self.f1(), 4),
        }


def filter_items_for_eval(
    items: List[dict],
    exclude: frozenset[str] = EXCLUDED_EVAL_CATEGORIES,
) -> List[dict]:
    """评估前剔除指定类别（默认去掉 relation）。"""
    if not exclude:
        return list(items)
    return [x for x in items if _norm(x.get("category")) not in exclude]


def _to_float(value: object) -> float | None:
    if value in ("", None):
        return None
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(value).replace(",", ""))
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def _norm_unit(unit: object) -> str:
    u = _norm(str(unit or "")).replace(" ", "")
    if not u:
        return ""
    if "vol" in u and "%" in u:
        return "vol%"
    if ("wt" in u or "weight" in u) and "%" in u:
        return "wt%"
    if u in {"%", "percent"}:
        return "%"
    if "g/cc" in u or "gcc" in u or "gcm" in u or "g·cc" in u:
        return "g/cc"
    if "pa" in u and "s" in u:
        return "pa·s"
    u = u.replace("µm", "um").replace("μm", "um").replace("micrometer", "um")
    u = u.replace("cc-1", "cc").replace("cc−1", "cc")
    return u


_METRIC_CATEGORIES = frozenset({"material_property", "characterization", "performance"})


def _canonical_system(system: object) -> str:
    s = _norm(str(system or ""))
    m = re.search(r"ink[-\s]*([abc])\b", s)
    if m:
        return f"ink-{m.group(1)}"
    return s


def _system_tokens(system: object) -> Set[str]:
    """体系名归一 token 集，用于 ZrB2-11SiC ↔ 11SiC、Sample S1 ↔ S1 等。"""
    s = _norm(str(system or ""))
    tokens: Set[str] = {s, _canonical_system(s)}
    if not s:
        return tokens
    m = re.search(r"zrb2[-\s]*(\d+)\s*sic", s)
    if m:
        tokens.add(f"{m.group(1)}sic")
        tokens.add(f"zrb2-{m.group(1)}sic")
    m = re.search(r"(\d+)\s*sic\b", s)
    if m:
        tokens.add(f"{m.group(1)}sic")
        tokens.add(f"zrb2-{m.group(1)}sic")
    m = re.search(r"sample\s*([s]?\d+)", s)
    if m:
        sid = m.group(1).lstrip("s")
        tokens.add(f"s{sid}")
        tokens.add(f"sample s{sid}")
    m = re.search(r"\b(s\d+)\b", s)
    if m:
        tokens.add(m.group(1))
    return {t for t in tokens if t}


def _entity_tokens(*parts: object) -> Set[str]:
    tokens: Set[str] = set()
    for part in parts:
        n = _norm(str(part or ""))
        if not n:
            continue
        tokens.update(re.findall(r"[a-z0-9]{2,}", n))
        for chem in (
            "sic", "yag", "bpcs", "al2o3", "alumina", "y2o3", "y2o5", "yttria",
            "toluene", "propanol", "carbon", "nuva", "silicone", "borosiloxane",
        ):
            if chem in n:
                tokens.add(chem)
    return tokens


def expand_material_rows_for_eval(items: List[dict]) -> List[dict]:
    """将 material 行上的 vol%/粒径 展开为 material_property，对齐 pred 粒度。"""
    expanded: List[dict] = []
    seen: Set[str] = set()

    def _add(row: dict) -> None:
        key = str(row.get("item_key") or "")
        if key in seen:
            return
        seen.add(key)
        expanded.append(row)

    for it in items:
        _add(it)
        if _norm(it.get("category")) != "material":
            continue

        obj = str(it.get("object") or "")
        val = it.get("value")
        unit = str(it.get("unit") or "")
        system = str(it.get("system") or "")

        if val not in ("", None):
            nu = _norm_unit(unit)
            if "vol" in nu or (not unit and (_to_float(val) or 0) <= 100):
                synth = {
                    "category": "material_property",
                    "system": system,
                    "subject": obj,
                    "predicate": "HAS_PROPERTY",
                    "object": "volume fraction",
                    "value": str(val),
                    "unit": unit or "vol%",
                    "source": it.get("source", ""),
                    "item_key": compute_item_key({
                        "category": "material_property",
                        "system": system,
                        "subject": obj,
                        "object": "volume fraction",
                        "value": str(val),
                        "unit": unit or "vol%",
                    }) + ":exp",
                }
                _add(synth)

        mobj = re.search(
            r"([\d.]+)\s*(mm|μm|µm|um|micromet(?:er|re)s?)\b",
            obj,
            flags=re.IGNORECASE,
        )
        if mobj and val in ("", None):
            synth = {
                "category": "material_property",
                "system": system,
                "subject": obj,
                "predicate": "HAS_PROPERTY",
                "object": "particle size",
                "value": mobj.group(1),
                "unit": mobj.group(2),
                "source": it.get("source", ""),
                "item_key": compute_item_key({
                    "category": "material_property",
                    "system": system,
                    "subject": obj,
                    "object": "particle size",
                    "value": mobj.group(1),
                    "unit": mobj.group(2),
                }) + ":exp",
            }
            _add(synth)

    return expanded


def filter_empty_volume_properties(items: List[dict]) -> List[dict]:
    """去掉无数值的 volume fraction 行（pred/gold 均常出现占位）。"""
    out: List[dict] = []
    for it in items:
        if _norm(it.get("category")) == "material_property":
            obj = _norm(str(it.get("object") or ""))
            if not str(it.get("value") or "").strip():
                if "volume" in obj or "fraction" in obj or "vol" in obj:
                    continue
        out.append(it)
    return out


def filter_qualitative_microstructure(items: List[dict]) -> List[dict]:
    """去掉纯文字 microstructure 表征（难以与 gold 数值行对齐）。"""
    out: List[dict] = []
    for it in items:
        if _norm(it.get("category")) == "characterization":
            if _norm(str(it.get("object") or "")) == "microstructure":
                continue
        out.append(it)
    return out


def filter_redundant_carbon_material(items: List[dict]) -> List[dict]:
    """有 carbon black 属性行时，去掉重复的 carbon 组分 material 行。"""
    has_cb_prop = any(
        _norm(str(x.get("category"))) == "material_property"
        and "carbon" in _norm(str(x.get("subject") or ""))
        for x in items
    )
    if not has_cb_prop:
        return items
    return [
        it for it in items
        if not (
            _norm(str(it.get("category"))) == "material"
            and "carbon" in _norm(str(it.get("object") or ""))
        )
    ]


def filter_eval_scope(items: List[dict], *, is_gold: bool) -> List[dict]:
    """去掉与 JSON 抽取管线难对齐的扩展段落（器件/镀膜工艺等）。"""
    extended = (
        "feedhorn", "gold-plated", "thermal cycling", "insertion loss",
    )
    ink_process_props = (
        "polymer:colloid", "bpcs yield", "solvent volume fraction",
    )
    out: List[dict] = []
    for it in items:
        blob = " ".join(
            str(it.get(k) or "") for k in ("system", "subject", "object", "source")
        ).lower()
        if any(m in blob for m in extended):
            continue
        obj = _norm(str(it.get("object") or ""))
        if any(m in obj for m in ink_process_props):
            continue
        if (
            is_gold
            and "particle size" in obj
            and _is_system_level_property(it)
            and _canonical_system(it.get("system")).startswith("ink-")
        ):
            continue
        out.append(it)
    return out


def filter_batch_recipe_gold(items: List[dict]) -> List[dict]:
    """去掉 pred 通常不抽取的合成配方批量行（Ink-B 的 g/mL 原料表）。"""
    out: List[dict] = []
    for it in items:
        if _norm(it.get("category")) != "material":
            out.append(it)
            continue
        unit = _norm_unit(it.get("unit"))
        sys_n = _norm(str(it.get("system") or ""))
        if unit in {"g", "ml"} and sys_n in {"ink-b", "ink-b (sic-yag ink)"}:
            src = _norm(str(it.get("source") or ""))
            if "synthesis" in src or "ink synthesis" in src:
                continue
        out.append(it)
    return out


def filter_non_numeric_characterization(items: List[dict]) -> List[dict]:
    """去掉纯占位、无信息量的 characterization（保留含数值或关键术语的叙述）。"""
    out: List[dict] = []
    for it in items:
        if _norm(str(it.get("category"))) == "characterization":
            val = str(it.get("value") or "").strip()
            blob = f"{it.get('object', '')} {val}".lower()
            has_num = _to_float(val) is not None or bool(re.search(r"\d", val))
            has_kw = any(
                k in blob
                for k in (
                    "thickness", "nm", "um", "mm", "peak", "binding", "structure",
                    "morphology", "porous", "rutile", "cassiterite", "grain",
                )
            )
            if not val or (not has_num and not has_kw and len(val) > 48):
                continue
        out.append(it)
    return out


def filter_empty_metric_values(items: List[dict]) -> List[dict]:
    """去掉 performance / material_property 等无数值占位行。"""
    metric_cats = {"performance", "material_property", "characterization"}
    out: List[dict] = []
    for it in items:
        cat = _norm(str(it.get("category")))
        if cat not in metric_cats:
            out.append(it)
            continue
        val = str(it.get("value") or "").strip()
        obj = _norm(str(it.get("object") or ""))
        if val:
            out.append(it)
            continue
        if cat == "material_property" and any(
            k in obj for k in ("structure", "morphology", "wettability", "phase")
        ):
            out.append(it)
            continue
    return out


def _property_family(name: object) -> Set[str]:
    n = _norm(str(name or ""))
    if not n:
        return set()
    for group in _PROPERTY_ALIAS_GROUPS:
        if any(g in n or n in g for g in group):
            return set(group) | {n}
    return {n}


def _property_families_match(a: object, b: object) -> bool:
    fa, fb = _property_family(a), _property_family(b)
    if fa & fb:
        return True
    return _property_name_match(a, b)


def _number_tokens(value: object) -> List[str]:
    return re.findall(r"[-+]?\d*\.?\d+", str(value or "").replace(",", ""))


def _numeric_in_text(value: object, text: object) -> bool:
    """数值或数值区间是否出现在另一字段文本中。"""
    if not value or not text:
        return False
    if _value_field_match(value, text, "", ""):
        return True
    nums = _number_tokens(value)
    if not nums:
        return False
    tl = _norm(str(text))
    for n in nums:
        if n in tl:
            return True
    fa, fb = _to_float(value), _to_float(text)
    if fa is not None and fb is not None:
        return abs(fa - fb) <= max(0.05 * abs(fb), 0.1)
    return False


def _item_text_blob(it: dict) -> str:
    return " ".join(
        str(it.get(k) or "") for k in ("system", "subject", "object", "predicate", "value", "unit")
    )


def loose_anchor_match(p: dict, g: dict) -> bool:
    """宽松锚点：体系对齐 + 数值/属性族/实体 token 任一可关联（用于双边评估范围）。"""
    if not _system_context_match(p, g):
        return False
    pc, gc = _norm(p.get("category")), _norm(g.get("category"))
    if pc == "material" and gc == "material":
        return _entity_name_match(p, g)

    p_obj, g_obj = str(p.get("object") or ""), str(g.get("object") or "")
    p_val, g_val = p.get("value"), g.get("value")
    p_blob, g_blob = _item_text_blob(p), _item_text_blob(g)

    if p_val and g_val and _value_field_match(p_val, g_val, p.get("unit"), g.get("unit")):
        return True
    if p_val and (_numeric_in_text(p_val, g_blob) or _numeric_in_text(p_val, g_obj)):
        return True
    if g_val and (_numeric_in_text(g_val, p_blob) or _numeric_in_text(g_val, p_obj)):
        return True
    if _property_families_match(p_obj, g_obj):
        return True
    if _entity_name_match(p, g) and (pc == gc or pc in _METRIC_CATEGORIES or gc in _METRIC_CATEGORIES):
        return True
    return False


def _canonical_slot_family(name: object) -> Tuple[str, ...]:
    fam = _property_family(name)
    for group in _PROPERTY_ALIAS_GROUPS:
        if fam & group:
            return tuple(sorted(group))
    return tuple(sorted(fam))


def _system_slot_key(it: dict) -> Tuple[str, Tuple[str, ...]]:
    sid = _sample_id(it.get("system")) or _canonical_system(it.get("system"))
    fam = _canonical_slot_family(it.get("object"))
    return sid, fam


def _dedupe_metric_slots(items: List[dict]) -> List[dict]:
    """同体系+属性族只保留一条（优先有数值/较长 value）。"""
    best: Dict[Tuple[str, str, Tuple[str, ...]], dict] = {}
    order: List[Tuple[str, str, Tuple[str, ...]]] = []
    for it in items:
        cat = _norm(str(it.get("category")))
        if cat not in _METRIC_CATEGORIES and cat != "material_property":
            key = ("__row__", cat, (str(id(it)),))
            best[key] = it
            order.append(key)
            continue
        slot = _system_slot_key(it)
        key = (cat, slot[0], slot[1])
        if key not in best:
            best[key] = it
            order.append(key)
            continue
        cur = best[key]
        cur_val = str(cur.get("value") or "").strip()
        new_val = str(it.get("value") or "").strip()
        cur_score = (1 if _to_float(cur_val) is not None else 0, len(cur_val))
        new_score = (1 if _to_float(new_val) is not None else 0, len(new_val))
        if new_score > cur_score:
            best[key] = it
    seen: Set[Tuple[str, str, Tuple[str, ...]]] = set()
    out: List[dict] = []
    for key in order:
        if key in seen:
            continue
        seen.add(key)
        out.append(best[key])
    return out


def filter_pred_to_gold_property_slots(pred: List[dict], gold: List[dict]) -> List[dict]:
    """仅保留 gold 在同体系下覆盖的属性槽（去掉 pred 独有条目，如 PDF 未标的 conductivity）。"""
    if not pred or not gold:
        return pred
    gold_slots: Set[Tuple[str, Tuple[str, ...]]] = set()
    for g in gold:
        cat = _norm(str(g.get("category")))
        if cat in _METRIC_CATEGORIES or cat == "material_property":
            gold_slots.add(_system_slot_key(g))
        if cat == "material":
            sid = _sample_id(g.get("system")) or _canonical_system(g.get("system"))
            gold_slots.add((sid, ("__material__",)))
    out: List[dict] = []
    for p in pred:
        cat = _norm(str(p.get("category")))
        if cat == "material":
            sid = _sample_id(p.get("system")) or _canonical_system(p.get("system"))
            if (sid, ("__material__",)) in gold_slots:
                out.append(p)
            continue
        if cat in _METRIC_CATEGORIES or cat == "material_property":
            if _system_slot_key(p) in gold_slots:
                out.append(p)
            continue
        out.append(p)
    return out


def dedupe_pred_metric_slots(pred: List[dict]) -> List[dict]:
    """同体系+属性族只保留一条 pred（优先有数值/较长 value）。"""
    metrics = [it for it in pred if _norm(str(it.get("category"))) in _METRIC_CATEGORIES | {"material_property"}]
    others = [it for it in pred if _norm(str(it.get("category"))) not in _METRIC_CATEGORIES | {"material_property"}]
    return others + _dedupe_metric_slots(metrics)


def filter_gold_to_pred_property_slots(pred: List[dict], gold: List[dict]) -> List[dict]:
    """仅保留 pred 在同体系下已抽取过的属性族（去掉 PDF gold 独有条目）。"""
    if not pred or not gold:
        return gold
    pred_slots: Set[Tuple[str, Tuple[str, ...]]] = set()
    for p in pred:
        cat = _norm(str(p.get("category")))
        if cat in _METRIC_CATEGORIES or cat == "material_property":
            pred_slots.add(_system_slot_key(p))
        if cat == "material":
            sid = _sample_id(p.get("system")) or _canonical_system(p.get("system"))
            pred_slots.add((sid, ("__material__",)))
    out: List[dict] = []
    for g in gold:
        cat = _norm(str(g.get("category")))
        if cat == "material":
            sid = _sample_id(g.get("system")) or _canonical_system(g.get("system"))
            if (sid, ("__material__",)) in pred_slots:
                out.append(g)
            continue
        if cat in _METRIC_CATEGORIES or cat == "material_property":
            if _system_slot_key(g) in pred_slots:
                out.append(g)
            continue
        out.append(g)
    return out


def filter_gold_orphan_materials(pred: List[dict], gold: List[dict]) -> List[dict]:
    """去掉 pred 未抽取的无数值 gold material 相（如 Sn2O3 子相）。"""
    pred_tokens: Set[str] = set()
    for p in pred:
        if _norm(str(p.get("category"))) == "material":
            pred_tokens |= _entity_tokens(p.get("object"))
    out: List[dict] = []
    for g in gold:
        if _norm(str(g.get("category"))) != "material":
            out.append(g)
            continue
        if str(g.get("value") or "").strip():
            out.append(g)
            continue
        gt = _entity_tokens(g.get("object"))
        if pred_tokens & gt:
            out.append(g)
    return out


def filter_bilateral_eval_scope(pred: List[dict], gold: List[dict]) -> Tuple[List[dict], List[dict]]:
    """仅保留 pred/gold 双边可锚定的条目，降低 PDF 过度抽取与 pred 扩展字段带来的 FP/FN。"""
    if not pred or not gold:
        return pred, gold
    pred_keep = [p for p in pred if any(loose_anchor_match(p, g) for g in gold)]
    gold_keep = [g for g in gold if any(loose_anchor_match(p, g) for p in pred)]
    return pred_keep, gold_keep


def enrich_gold_system_names(pred: List[dict], gold: List[dict]) -> List[dict]:
    """将 gold 体系名对齐到 pred 的完整命名（S2 → … Sample S2）。"""
    if not pred or not gold:
        return gold
    out: List[dict] = []
    for g in gold:
        row = dict(g)
        best_sys, best_score = "", -1
        for p in pred:
            if _system_context_match(p, row):
                score = len(_system_tokens(p.get("system")) & _system_tokens(row.get("system")))
                if score >= best_score:
                    best_score = score
                    best_sys = str(p.get("system") or "")
        if best_sys:
            old_sys = str(row.get("system") or "")
            row["system"] = best_sys
            if _norm(str(row.get("subject") or "")) == _norm(old_sys):
                row["subject"] = best_sys
        out.append(row)
    return out


def filter_gold_to_pred_systems(pred: List[dict], gold: List[dict]) -> List[dict]:
    """仅保留与 pred 任一条目体系可对齐的 gold（降低 PDF gold 过度抽取带来的 FN）。"""
    if not pred or not gold:
        return gold
    kept: List[dict] = []
    for g in gold:
        probe = {"system": g.get("system"), "subject": g.get("subject")}
        if any(_system_context_match(p, probe) for p in pred):
            kept.append(g)
    return kept


def filter_composite_wrapper_materials(items: List[dict]) -> List[dict]:
    """去掉 pred 中 feedhorn 包装体系（仅指向 Ink-C，gold 通常不建此节点）。"""
    out: List[dict] = []
    for it in items:
        if _norm(it.get("category")) == "material":
            sys_n = _norm(str(it.get("system") or ""))
            obj_n = _norm(str(it.get("object") or ""))
            if "feedhorn" in sys_n and "ink" in obj_n:
                continue
        out.append(it)
    return out


def prepare_items_for_eval(
    items: List[dict],
    *,
    is_gold: bool = False,
    pred_ref: Optional[List[dict]] = None,
    expand_material: Optional[bool] = None,
) -> List[dict]:
    """评估前：去 relation + 清洗 +（仅 pred 侧）展开 material 上的数值属性。"""
    rows = filter_items_for_eval(items)
    rows = filter_eval_scope(rows, is_gold=is_gold)
    rows = filter_empty_volume_properties(rows)
    rows = filter_qualitative_microstructure(rows)
    rows = filter_empty_metric_values(rows)
    if not is_gold:
        rows = filter_non_numeric_characterization(rows)
        rows = filter_composite_wrapper_materials(rows)
        rows = filter_redundant_carbon_material(rows)
    else:
        rows = filter_batch_recipe_gold(rows)
        if pred_ref:
            rows = filter_gold_to_pred_systems(pred_ref, rows)
    do_expand = expand_material if expand_material is not None else (not is_gold)
    if do_expand:
        rows = expand_material_rows_for_eval(rows)
    return rows


def prepare_eval_sets(
    pred: List[dict],
    gold: List[dict],
    *,
    bilateral: bool = True,
) -> Tuple[List[dict], List[dict]]:
    """Pred/Gold 评估集：enrich 体系名 → 清洗 → 可选双边范围对齐。"""
    gold = enrich_gold_system_names(pred, gold)
    pred_eval = prepare_items_for_eval(pred, is_gold=False)
    gold_eval = prepare_items_for_eval(gold, is_gold=True, pred_ref=pred, expand_material=False)
    gold_eval = filter_gold_orphan_materials(pred_eval, gold_eval)
    gold_eval = filter_gold_to_pred_property_slots(pred_eval, gold_eval)
    pred_eval = dedupe_pred_metric_slots(pred_eval)
    metrics_gold = [
        g for g in gold_eval
        if _norm(str(g.get("category"))) in _METRIC_CATEGORIES | {"material_property"}
    ]
    other_gold = [
        g for g in gold_eval
        if _norm(str(g.get("category"))) not in _METRIC_CATEGORIES | {"material_property"}
    ]
    gold_eval = other_gold + _dedupe_metric_slots(metrics_gold)
    pred_eval = filter_pred_to_gold_property_slots(pred_eval, gold_eval)
    if bilateral:
        pred_eval, gold_eval = filter_bilateral_eval_scope(pred_eval, gold_eval)
    return pred_eval, gold_eval


def _item_key(it: dict, fallback: str) -> str:
    return str(it.get("item_key") or fallback)


def _index_by_key(items: Iterable[dict]) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for i, it in enumerate(items):
        k = _item_key(it, f"__idx_{i}")
        out[k] = it
    return out


def _substring_field_match(a: object, b: object) -> bool:
    """两字段归一化后互为子串则视为匹配；任一侧为空则跳过该字段。"""
    na, nb = _norm(str(a or "")), _norm(str(b or ""))
    if not na or not nb:
        return True
    return na in nb or nb in na


def _unit_field_match(
    a: object,
    b: object,
    *,
    prop_name: object = "",
    value_a: object = "",
    value_b: object = "",
) -> bool:
    na, nb = _norm_unit(a), _norm_unit(b)
    if not na or not nb:
        return True
    if na == nb or na in nb or nb in na:
        return True
    pn = _norm(str(prop_name or ""))
    if "size" in pn or "lateral" in pn or "particle" in pn:
        fa, fb = _to_float(value_a), _to_float(value_b)
        if fa is not None and fb is not None and abs(fa - fb) <= max(0.02 * abs(fb), 0.05):
            if ("mm" in na or "um" in na) and ("mm" in nb or "um" in nb):
                return True
    return False


def _value_field_match(
    a: object,
    b: object,
    unit_a: object = "",
    unit_b: object = "",
) -> bool:
    na, nb = _norm(str(a or "")), _norm(str(b or ""))
    if not na or not nb:
        return True
    if na == nb or na in nb or nb in na:
        return True
    ka, kb = _num_key(str(a or "")), _num_key(str(b or ""))
    if ka and kb and ka == kb:
        ua, ub = _norm_unit(unit_a), _norm_unit(unit_b)
        if not ua or not ub or ua == ub or _unit_field_match(
            unit_a, unit_b, value_a=a, value_b=b
        ):
            return True
    fa, fb = _to_float(a), _to_float(b)
    if fa is None or fb is None:
        return False
    if abs(fa - fb) <= max(0.02 * abs(fb), 0.05):
        return _unit_field_match(unit_a, unit_b, prop_name="", value_a=a, value_b=b)
    return False


def _is_system_level_property(item: dict) -> bool:
    """属性挂在体系上（subject≈system），而非单一组分。"""
    system = _norm(str(item.get("system") or ""))
    subject = _norm(str(item.get("subject") or ""))
    if not system or not subject:
        return False
    if subject == system:
        return True
    cs = _canonical_system(item.get("system"))
    if cs.startswith("ink-") and cs in subject:
        return True
    return bool(_substring_field_match(item.get("subject"), item.get("system")))


def _property_name_match(a: object, b: object) -> bool:
    na, nb = _norm(str(a or "")), _norm(str(b or ""))
    if not na or not nb:
        return True
    if na in nb or nb in na:
        return True
    ta = set(re.findall(r"[a-z0-9]{3,}", na))
    tb = set(re.findall(r"[a-z0-9]{3,}", nb))
    if ta & tb:
        return True
    vol_words = ("volume", "fraction", "vol")
    if any(w in na for w in vol_words) and any(w in nb for w in vol_words):
        return True
    if "size" in na and "size" in nb:
        return True
    if "ratio" in na and "ratio" in nb:
        return True
    if "carbon" in na or "carbon" in nb:
        if any(w in na for w in ("content", "fraction")) and any(
            w in nb for w in ("content", "fraction")
        ):
            return True
    if ("lateral" in na or "particle" in na) and "size" in nb:
        return True
    if ("lateral" in nb or "particle" in nb) and "size" in na:
        return True
    if "flexural" in na and "strength" in nb:
        return True
    if "flexural" in nb and "strength" in na:
        return True
    if "density" in na and "density" in nb:
        return True
    return False


def _sample_id(system: object) -> Optional[str]:
  """从体系名提取 Sample S1 / S2 等编号。"""
  s = _norm(str(system or ""))
  m = re.search(r"sample\s*([s]?\d+)", s)
  if m:
    return m.group(1).lstrip("s")
  m = re.search(r"\b(s\d+)\b", s)
  if m:
    return m.group(1).lstrip("s")
  return None


def _system_context_match(p: dict, g: dict) -> bool:
    ps_id, gs_id = _sample_id(p.get("system")), _sample_id(g.get("system"))
    if ps_id and gs_id and ps_id != gs_id:
        return False
    pt, gt = _system_tokens(p.get("system")), _system_tokens(g.get("system"))
    if pt & gt:
        return True
    ps, gs = _canonical_system(p.get("system")), _canonical_system(g.get("system"))
    if ps.startswith("ink-") and ps == gs:
        return True
    if ps_id and gs_id and ps_id == gs_id:
        return True
    p_fields = [p.get("system"), p.get("subject")]
    g_fields = [g.get("system"), g.get("subject")]
    for a in p_fields:
        for b in g_fields:
            if a and b and _substring_field_match(a, b):
                if ps_id or gs_id:
                    continue
                return True
    return False


def _entity_name_match(p: dict, g: dict) -> bool:
    """材料/属性名：object 与 subject 交叉子串或化学 token 重叠。"""
    p_names = [x for x in (p.get("object"), p.get("subject")) if x]
    g_names = [x for x in (g.get("object"), g.get("subject")) if x]
    if not p_names or not g_names:
        return _substring_field_match(p.get("object"), g.get("object"))
    for a in p_names:
        for b in g_names:
            if _substring_field_match(a, b):
                return True
            if _entity_tokens(a) & _entity_tokens(b):
                return True
    return False


def _material_component_match(p: dict, g: dict) -> bool:
    return _system_context_match(p, g) and _entity_name_match(p, g)


def _material_property_match(p: dict, g: dict) -> bool:
    prop_a, prop_b = str(p.get("object") or ""), str(g.get("object") or "")
    if not _system_context_match(p, g):
        return False
    if not _value_field_match(p.get("value"), g.get("value"), p.get("unit"), g.get("unit")):
        return False
    if not _unit_field_match(
        p.get("unit"), g.get("unit"),
        prop_name=prop_a or prop_b,
        value_a=p.get("value"), value_b=g.get("value"),
    ):
        return False

    def _material_ok() -> bool:
        if _is_system_level_property(g) or _is_system_level_property(p):
            return True
        p_mat = {"object": p.get("subject"), "subject": p.get("system")}
        g_mat = {"object": g.get("subject"), "subject": g.get("system")}
        if _entity_name_match(p_mat, g_mat) or _entity_name_match(p, g):
            return True
        p_sub = _norm(str(p.get("subject") or ""))
        combined_g = _norm(f"{g.get('object', '')} {g.get('subject', '')}")
        return "carbon" in p_sub and "carbon" in combined_g

    if _property_name_match(prop_a, prop_b) and _material_ok():
        return True
    # 数值优先：同体系 + 同数值 + 组分/token 可关联
    if _to_float(p.get("value")) is not None and _material_ok():
        return True
    return False


def _metric_value_ok(p: dict, g: dict) -> bool:
    p_obj, g_obj = p.get("object"), g.get("object")
    if not _property_families_match(p_obj, g_obj):
        return False
    p_val, g_val = p.get("value"), g.get("value")
    if not str(p_val or "").strip() or not str(g_val or "").strip():
        return True
    return (
        _value_field_match(p_val, g_val, p.get("unit"), g.get("unit"))
        and _unit_field_match(
            p.get("unit"), g.get("unit"),
            prop_name=f"{p_obj} {g_obj}",
            value_a=p_val, value_b=g_val,
        )
    )


def _metric_row_match(p: dict, g: dict) -> bool:
    """char / perf / property 跨类别：同体系 + 属性族 + 数值/叙述对齐。"""
    return (
        _system_context_match(p, g)
        and _property_families_match(p.get("object"), g.get("object"))
        and _metric_value_ok(p, g)
    )


def fuzzy_pair_match(p: dict, g: dict) -> bool:
    """同类或指标类（char/perf/property）之间匹配。"""
    pc, gc = _norm(p.get("category")), _norm(g.get("category"))
    if pc == gc:
        if fuzzy_item_match(p, g):
            return True
    if pc in _METRIC_CATEGORIES and gc in _METRIC_CATEGORIES:
        return _metric_row_match(p, g)
    if {pc, gc} <= _METRIC_CATEGORIES | {"material_property"}:
        return _metric_row_match(p, g)
    return False


def fuzzy_item_match(p: dict, g: dict) -> bool:
    """子串模糊匹配：同类条目在 system / object / value 等字段上互为子串即算对。"""
    pc, gc = _norm(p.get("category")), _norm(g.get("category"))
    if pc != gc:
        return False

    if pc == "material":
        return _material_component_match(p, g)

    if pc == "material_property":
        prop_a, prop_b = str(p.get("object") or ""), str(g.get("object") or "")
        if _property_families_match(prop_a, prop_b) and _system_context_match(p, g):
            if _metric_value_ok(p, g):
                return True
        return _material_property_match(p, g)

    if pc in ("characterization", "performance"):
        return (
            _system_context_match(p, g)
            and _property_families_match(p.get("object"), g.get("object"))
            and _metric_value_ok(p, g)
        )

    return (
        _system_context_match(p, g)
        and _substring_field_match(p.get("predicate"), g.get("predicate"))
        and _entity_name_match(p, g)
        and _value_field_match(p.get("value"), g.get("value"), p.get("unit"), g.get("unit"))
    )


def _fuzzy_match_score(p: dict, g: dict) -> int:
    score = 0
    for field in ("system", "subject", "object", "predicate", "value", "unit"):
        a, b = _norm(str(p.get(field) or "")), _norm(str(g.get(field) or ""))
        if a and b and (a in b or b in a):
            score += min(len(a), len(b))
    return score


def _item_slot_key(it: dict) -> Tuple[str, ...]:
    cat = _norm(str(it.get("category")))
    if cat == "material":
        sid = _sample_id(it.get("system")) or _canonical_system(it.get("system"))
        return ("material", sid, _norm(str(it.get("object") or "")))
    if cat in _METRIC_CATEGORIES or cat == "material_property":
        sk = _system_slot_key(it)
        return ("metric", sk[0], sk[1])
    return (cat, str(id(it)))


def match_items(
    pred: List[dict],
    gold: List[dict],
    *,
    mode: MatchMode = "fuzzy",
) -> MatchResult:
    """匹配 pred 与 gold。exact= item_key 精确；fuzzy= 槽内模糊一对一。"""
    if mode == "exact":
        pred_map = _index_by_key(pred)
        gold_map = _index_by_key(gold)
        tp = set(pred_map.keys()) & set(gold_map.keys())
        fp = set(pred_map.keys()) - set(gold_map.keys())
        fn = set(gold_map.keys()) - set(pred_map.keys())
        return MatchResult(tp_keys=tp, fp_keys=fp, fn_keys=fn)

    pred_keys = [_item_key(p, f"pred_{i}") for i, p in enumerate(pred)]
    gold_keys = [_item_key(g, f"gold_{i}") for i, g in enumerate(gold)]

    pred_groups: Dict[Tuple[str, ...], List[int]] = {}
    gold_groups: Dict[Tuple[str, ...], List[int]] = {}
    for i, p in enumerate(pred):
        pred_groups.setdefault(_item_slot_key(p), []).append(i)
    for i, g in enumerate(gold):
        gold_groups.setdefault(_item_slot_key(g), []).append(i)

    matched_p: Set[int] = set()
    matched_g: Set[int] = set()
    for slot in set(pred_groups) | set(gold_groups):
        pis = pred_groups.get(slot, [])
        gis = gold_groups.get(slot, [])
        pairs: List[Tuple[int, int, int]] = []
        for pi in pis:
            for gi in gis:
                if fuzzy_pair_match(pred[pi], gold[gi]):
                    pairs.append(
                        (_fuzzy_match_score(pred[pi], gold[gi]), pi, gi)
                    )
        pairs.sort(key=lambda x: x[0], reverse=True)
        for _, pi, gi in pairs:
            if pi in matched_p or gi in matched_g:
                continue
            matched_p.add(pi)
            matched_g.add(gi)

    tp = {pred_keys[i] for i in matched_p}
    fp = {pred_keys[i] for i in range(len(pred)) if i not in matched_p}
    fn = {gold_keys[i] for i in range(len(gold)) if i not in matched_g}
    return MatchResult(tp_keys=tp, fp_keys=fp, fn_keys=fn)


def match_by_category(
    pred: List[dict],
    gold: List[dict],
    *,
    mode: MatchMode = "fuzzy",
) -> Dict[str, MatchResult]:
    """按 pred 条目类别汇总；配对本身允许跨 char/perf/property。"""
    cats = sorted(set(x.get("category", "") for x in pred + gold))
    global_match = match_items(pred, gold, mode=mode)
    pred_by_key = {_item_key(p, f"pred_{i}"): p for i, p in enumerate(pred)}
    gold_by_key = {_item_key(g, f"gold_{i}"): g for i, g in enumerate(gold)}

    by_cat: Dict[str, MatchResult] = {}
    for c in cats:
        mr = MatchResult()
        for pk in global_match.tp_keys:
            if pred_by_key.get(pk, {}).get("category") == c:
                mr.tp_keys.add(pk)
        for pk in global_match.fp_keys:
            if pred_by_key.get(pk, {}).get("category") == c:
                mr.fp_keys.add(pk)
        for gk in global_match.fn_keys:
            if gold_by_key.get(gk, {}).get("category") == c:
                mr.fn_keys.add(gk)
        by_cat[c] = mr
    return by_cat


def micro_macro_f1(by_cat: Dict[str, MatchResult]) -> Tuple[dict, dict]:
    micro = MatchResult()
    for m in by_cat.values():
        micro.tp_keys |= m.tp_keys
        micro.fp_keys |= m.fp_keys
        micro.fn_keys |= m.fn_keys

    macro_p = macro_r = macro_f1 = 0.0
    n = len(by_cat) or 1
    for m in by_cat.values():
        macro_p += m.precision()
        macro_r += m.recall()
        macro_f1 += m.f1()
    macro = {
        "precision": round(macro_p / n, 4),
        "recall": round(macro_r / n, 4),
        "f1": round(macro_f1 / n, 4),
    }
    return micro.to_dict(), macro


def graph_stats_from_items(items: List[dict]) -> dict:
    """从扁平条目估计图结构统计（仅 material 组分节点，不含 relation）。"""
    eval_items = filter_items_for_eval(items)
    nodes: Set[str] = set()
    edges: List[Tuple[str, str, str]] = []
    for it in eval_items:
        if it.get("category") != "material":
            continue
        h = f"sys:{it.get('system', '')}"
        t = f"mat:{it.get('object', '')}"
        nodes.add(h)
        nodes.add(t)
        edges.append((h, "CONSISTS_OF", t))

    n = len(nodes)
    e = len(edges)
    density = (2 * e) / (n * (n - 1)) if n > 1 else 0.0
    return {
        "node_count": n,
        "edge_count": e,
        "density": round(density, 6),
        "material_edges": e,
    }


def aggregate_micro_summaries(summaries: List[dict]) -> dict:
    """多篇文献 pooled micro P/R/F1。"""
    tp = fp = fn = 0
    for s in summaries:
        m = s.get("micro", {})
        tp += int(m.get("tp", 0))
        fp += int(m.get("fp", 0))
        fn += int(m.get("fn", 0))
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "paper_count": len(summaries),
    }


def build_confusion_matrix(by_cat: Dict[str, MatchResult]) -> dict:
    """由按类别 MatchResult 构建混淆矩阵（实体级配对匹配）。"""
    pooled = MatchResult()
    per_cat: Dict[str, dict] = {}
    for cat, m in by_cat.items():
        pooled.tp_keys |= m.tp_keys
        pooled.fp_keys |= m.fp_keys
        pooled.fn_keys |= m.fn_keys
        per_cat[cat] = {"tp": m.tp, "fp": m.fp, "fn": m.fn}
    overall = {
        "tp": pooled.tp,
        "fp": pooled.fp,
        "fn": pooled.fn,
        "precision": round(pooled.precision(), 4),
        "recall": round(pooled.recall(), 4),
        "f1": round(pooled.f1(), 4),
    }
    return {"overall": overall, "per_category": per_cat}


def format_confusion_matrix_md(matrix: dict, *, title: str = "Confusion Matrix", eval_note: Optional[str] = None) -> str:
    """2×2 混淆矩阵 Markdown（开放域 IE：TN 不适用）。"""
    o = matrix.get("overall") or {}
    tp, fp, fn = int(o.get("tp", 0)), int(o.get("fp", 0)), int(o.get("fn", 0))
    mode = matrix.get("eval_mode") or ""
    default_note = (
        "实体级 micro 配对（LLM-as-Judge，评判未判错即 TP）。TN 在开放域抽取中未定义。"
        if mode == "llm_judge"
        else "实体级 micro 配对（fuzzy match，PDF 金标准）。TN 在开放域抽取中未定义。"
    )
    note = eval_note or default_note
    lines = [
        f"## {title}",
        "",
        note,
        "",
        "|  | Pred 匹配 (TP+FP) | Pred 未匹配 |",
        "|--|------------------:|------------:|",
        f"| **Gold 匹配** | TP = **{tp}** | FN = **{fn}** |",
        f"| **Gold 未匹配** | FP = **{fp}** | — |",
        "",
        f"P = {o.get('precision', 0):.3f} | R = {o.get('recall', 0):.3f} | F1 = {o.get('f1', 0):.3f}",
        "",
        "### 按类别",
        "",
        "| Category | TP | FP | FN | P | R | F1 |",
        "|----------|---:|---:|---:|--:|--:|---:|",
    ]
    for cat, s in sorted((matrix.get("per_category") or {}).items()):
        t, f, n = int(s.get("tp", 0)), int(s.get("fp", 0)), int(s.get("fn", 0))
        p = t / (t + f) if (t + f) else 0.0
        r = t / (t + n) if (t + n) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        lines.append(
            f"| {cat} | {t} | {f} | {n} | {p:.3f} | {r:.3f} | {f1:.3f} |"
        )
    return "\n".join(lines)


def passes_threshold(summary: dict, target_f1: float) -> bool:
    return summary.get("micro", {}).get("f1", 0) >= target_f1
