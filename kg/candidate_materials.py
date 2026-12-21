"""
从 MatReason 语义命中、KG 证据、MP 预筛结果汇总「候选成分」列表。
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

_FORMULA_RE = re.compile(r"\b((?:[A-Z][a-z]?\d*(?:\.\d+)?){1,6}(?:[A-Z][a-z]?\d*)*)\b")

_GENERIC_SKIP = frozenset(
    {
        "si",
        "sio2",
        "glass",
        "substrate",
        "layer",
        "film",
        "metal",
        "au",
        "ag",
        "al",
        "cu",
        "pt",
        "cr",
        "ni",
        "ti",
        "empty",
        "nan",
        "none",
        "the",
        "and",
    }
)


def _norm_key(name: str) -> str:
    return re.sub(r"\s+", " ", (name or "").strip()).lower()


def _is_useful_material(name: str) -> bool:
    t = (name or "").strip()
    if len(t) < 2 or len(t) > 80:
        return False
    if _norm_key(t) in _GENERIC_SKIP:
        return False
    if t.isdigit():
        return False
    return True


def _add_candidate(
    bucket: Dict[str, dict],
    name: str,
    *,
    source: str,
    score: float = 0.0,
    mp_id: str = "",
    band_gap_ev: Optional[float] = None,
    doi: str = "",
    sys_id: str = "",
) -> None:
    if not _is_useful_material(name):
        return
    key = _norm_key(name)
    row = bucket.get(key)
    if row is None:
        bucket[key] = {
            "material": name.strip(),
            "sources": [source],
            "semantic_score": score,
            "mp_id": mp_id or None,
            "band_gap_ev": band_gap_ev,
            "supporting_doi": [doi] if doi else [],
            "supporting_sys_id": [sys_id] if sys_id else [],
        }
        return
    if source not in row["sources"]:
        row["sources"].append(source)
    if score > float(row.get("semantic_score") or 0):
        row["semantic_score"] = score
    if mp_id and not row.get("mp_id"):
        row["mp_id"] = mp_id
    if band_gap_ev is not None and row.get("band_gap_ev") is None:
        row["band_gap_ev"] = band_gap_ev
    if doi and doi not in row["supporting_doi"]:
        row["supporting_doi"].append(doi)
    if sys_id and sys_id not in row["supporting_sys_id"]:
        row["supporting_sys_id"].append(sys_id)


def extract_from_evidence_rows(
    evidence: Sequence[dict],
    *,
    source: str = "matreason_kg",
) -> List[str]:
    """从 KG 证据行的 materials / device_name 抽取名称。"""
    names: List[str] = []
    for row in evidence:
        doi = str(row.get("doi") or "")
        sys_id = str(row.get("sys_id") or "")
        score = float(row.get("semantic_score") or 0.0)
        for m in row.get("materials") or []:
            if isinstance(m, str):
                names.append(m)
        for p in row.get("material_properties") or []:
            if isinstance(p, dict) and p.get("material"):
                names.append(str(p["material"]))
        on = row.get("device_name") or row.get("system_name")
        if isinstance(on, str) and len(on) < 60:
            for fm in _FORMULA_RE.findall(on):
                names.append(fm)
    return names


def build_candidate_materials(
    *,
    mp_candidates: Sequence[Any],
    evidence: Sequence[dict],
    semantic_context: Sequence[dict],
    plan_material_keywords: str = "",
    semantic_hits: Optional[Sequence[dict]] = None,
    max_candidates: int = 15,
) -> List[dict]:
    """
    合并 MP、MatReason 语义体系证据、索引卡片中的材料名，按 semantic_score 与来源多样性排序。
    """
    bucket: Dict[str, dict] = {}

    for mp in mp_candidates:
        if hasattr(mp, "as_dict"):
            d = mp.as_dict()
        elif isinstance(mp, dict):
            d = mp
        else:
            continue
        _add_candidate(
            bucket,
            d.get("formula") or "",
            source="materials_project",
            mp_id=str(d.get("mp_id") or ""),
            band_gap_ev=d.get("band_gap_ev"),
        )

    for row in evidence:
        doi = str(row.get("doi") or "")
        sys_id = str(row.get("sys_id") or "")
        score = float(row.get("semantic_score") or 0.0)
        for m in row.get("materials") or []:
            if isinstance(m, str):
                _add_candidate(
                    bucket, m, source="matreason_kg", score=score, doi=doi, sys_id=sys_id
                )

    for card in semantic_context:
        text = str(
            card.get("semantic_index_card") or card.get("matsci_index_card") or ""
        )
        doi = str(card.get("doi") or "")
        sys_id = str(card.get("sys_id") or "")
        sc = float(card.get("cosine_score") or 0.0)
        if "materials:" in text.lower():
            part = text.lower().split("materials:", 1)[-1].split("|", 1)[0]
            for chunk in re.split(r"[,;，、]", part):
                _add_candidate(
                    bucket, chunk.strip(), source="matreason_index", score=sc, doi=doi, sys_id=sys_id
                )
        for fm in _FORMULA_RE.findall(text):
            _add_candidate(
                bucket, fm, source="matreason_index", score=sc, doi=doi, sys_id=sys_id
            )

    if plan_material_keywords:
        for t in plan_material_keywords.split(","):
            _add_candidate(bucket, t.strip(), source="query_plan")

    ranked = sorted(
        bucket.values(),
        key=lambda r: (
            -float(r.get("semantic_score") or 0),
            -len(r.get("sources") or []),
            r.get("material") or "",
        ),
    )
    return ranked[:max_candidates]


def material_terms_for_kg(candidates: List[dict], max_terms: int = 8) -> List[str]:
    """挑选用于 KG 材料反查的短关键词（避免过长整句）。"""
    terms: List[str] = []
    seen: set[str] = set()
    for row in candidates:
        mat = (row.get("material") or "").strip()
        if not mat:
            continue
        # 优先化学式/短名
        short = mat
        if len(mat) > 24:
            m = _FORMULA_RE.search(mat)
            short = m.group(1) if m else mat[:20]
        key = _norm_key(short)
        if key in seen:
            continue
        seen.add(key)
        terms.append(short)
        if len(terms) >= max_terms:
            break
    return terms
