"""
跨体系工艺/外延兼容性判断（规则层，非语义相似度）。

用于 brief 跨体系综合与类比假设过滤，拒绝明显不可同栈集成的材料组合。
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# 材料族标签
FAMILY_GESN = "gesn_iv"
FAMILY_III_V = "iii_v"
FAMILY_PEROVSKITE = "perovskite"
FAMILY_OXIDE = "oxide_passivation"
FAMILY_2D = "2d_layered"
FAMILY_QD = "quantum_dot"
FAMILY_MXENE = "mxene_electrode"
FAMILY_SI_CMOS = "si_cmos"
FAMILY_OTHER = "other"

_INCOMPATIBLE_PAIRS: Set[frozenset[str]] = {
    frozenset({FAMILY_GESN, FAMILY_III_V}),
    frozenset({FAMILY_GESN, FAMILY_PEROVSKITE}),
    frozenset({FAMILY_GESN, FAMILY_QD}),
    frozenset({FAMILY_III_V, FAMILY_PEROVSKITE}),
    frozenset({FAMILY_III_V, FAMILY_2D}),
    frozenset({FAMILY_III_V, FAMILY_MXENE}),
    frozenset({FAMILY_PEROVSKITE, FAMILY_III_V}),
    frozenset({FAMILY_SI_CMOS, FAMILY_GESN}),
}

_COMPATIBLE_PAIRS: Set[frozenset[str]] = {
    frozenset({FAMILY_GESN, FAMILY_OXIDE}),
    frozenset({FAMILY_III_V, FAMILY_OXIDE}),
    frozenset({FAMILY_GESN, FAMILY_GESN}),
    frozenset({FAMILY_III_V, FAMILY_III_V}),
}

_TOKEN_TO_FAMILY: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"gesn|ge[\s\-]?sn|ge1[\s\-]?xsn", re.I), FAMILY_GESN),
    (re.compile(r"ingaas|gainas|gaas|inas|inp|algaas|inasb|antimonide|gainasp", re.I), FAMILY_III_V),
    (re.compile(r"perovskite|ch3nh3|fapbi|cspbi", re.I), FAMILY_PEROVSKITE),
    (re.compile(r"al2o3|al₂o₃|hfo2|hfo₂|sio2|zno.*passiv|surface passiv", re.I), FAMILY_OXIDE),
    (re.compile(r"mxene|ti3c2|mo2ti2c3", re.I), FAMILY_MXENE),
    (re.compile(r"graphene|wse2|mos2|telluride|\b2d\b", re.I), FAMILY_2D),
    (re.compile(r"quantum dot|qdip|qdot|\bqd\b", re.I), FAMILY_QD),
    (re.compile(r"sos\b|cmos|soi\b", re.I), FAMILY_SI_CMOS),
    (re.compile(r"\bge\b|germanium", re.I), FAMILY_GESN),
    (re.compile(r"\bsn\b|tin", re.I), FAMILY_GESN),
]


def material_family(label: str) -> str:
    text = (label or "").strip()
    if not text:
        return FAMILY_OTHER
    for pat, fam in _TOKEN_TO_FAMILY:
        if pat.search(text):
            return fam
    return FAMILY_OTHER


def families_from_row(row: dict) -> Set[str]:
    out: Set[str] = set()
    for key in ("materials", "processes", "device_name", "system_name"):
        val = row.get(key)
        items: List[str] = []
        if isinstance(val, str):
            items = [val]
        elif isinstance(val, list):
            items = [str(x) for x in val if x]
        for item in items:
            fam = material_family(item)
            if fam != FAMILY_OTHER:
                out.add(fam)
    return out or {FAMILY_OTHER}


def pair_compatible(fam_a: str, fam_b: str) -> bool:
    if fam_a == fam_b:
        return True
    if fam_a == FAMILY_OTHER or fam_b == FAMILY_OTHER:
        return True
    pair = frozenset({fam_a, fam_b})
    if pair in _INCOMPATIBLE_PAIRS:
        return False
    if pair in _COMPATIBLE_PAIRS:
        return True
    # 默认同族可组合；氧化钝化可与多数半导体组合
    if FAMILY_OXIDE in pair:
        other = fam_a if fam_b == FAMILY_OXIDE else fam_b
        return other in (FAMILY_GESN, FAMILY_III_V, FAMILY_2D)
    return fam_a == fam_b


def stack_compatible(families: Sequence[str]) -> Tuple[bool, str]:
    uniq = [f for f in dict.fromkeys(families) if f and f != FAMILY_OTHER]
    if len(uniq) <= 1:
        return True, "single_family"
    for i, a in enumerate(uniq):
        for b in uniq[i + 1 :]:
            if not pair_compatible(a, b):
                return False, f"incompatible:{a}+{b}"
    return True, "compatible_stack"


def build_compatibility_report(
    rows: Sequence[dict],
    *,
    partial_match: Optional[dict] = None,
) -> Dict[str, Any]:
    """从证据/分指标 leader 提取材料族并生成兼容/不兼容组合建议。"""
    anchors: List[dict] = []
    seen: Set[Tuple[str, str]] = set()

    for row in rows:
        key = (str(row.get("doi") or ""), str(row.get("sys_id") or ""))
        if not key[0] or key in seen:
            continue
        seen.add(key)
        fams = sorted(families_from_row(row))
        anchors.append(
            {
                "doi": key[0],
                "sys_id": key[1],
                "families": fams,
                "materials": (row.get("materials") or [])[:4],
            }
        )

    if partial_match:
        for block in partial_match.get("per_metric") or []:
            for leader in block.get("leaders") or []:
                key = (str(leader.get("doi") or ""), str(leader.get("sys_id") or ""))
                if not key[0] or key in seen:
                    continue
                seen.add(key)
                cluster = str(leader.get("cluster") or "")
                fams = [material_family(cluster)] if cluster else []
                anchors.append(
                    {
                        "doi": key[0],
                        "sys_id": key[1],
                        "families": fams or [FAMILY_OTHER],
                        "materials": [cluster] if cluster else [],
                        "metric": block.get("metric"),
                    }
                )

    suggestions: List[dict] = []
    rejected: List[dict] = []
    for i, a in enumerate(anchors):
        for b in anchors[i + 1 :]:
            fams = list(dict.fromkeys((a.get("families") or []) + (b.get("families") or [])))
            ok, reason = stack_compatible(fams)
            entry = {
                "system_a": a.get("sys_id"),
                "doi_a": a.get("doi"),
                "system_b": b.get("sys_id"),
                "doi_b": b.get("doi"),
                "families": fams,
                "compatible": ok,
                "reason": reason,
            }
            if ok and FAMILY_MXENE in fams and FAMILY_III_V in fams:
                entry["compatible"] = False
                entry["reason"] = "mxene_is_electrode_not_passivation"
                rejected.append(entry)
                continue
            if ok:
                suggestions.append(entry)
            else:
                rejected.append(entry)

    return {
        "anchors": anchors,
        "compatible_pairs": suggestions[:12],
        "incompatible_pairs": rejected[:12],
        "rules_note": (
            "Incompatible = cannot co-grow in ONE epitaxy stack. "
            "MXene/graphene are electrodes/2D contacts — NOT oxide passivation (do not label as Al2O3-class). "
            "GeSn waveguide PIN and commercial InGaAs/InP remain valid STANDALONE routes (see L3 engineering)."
        ),
    }


def format_compatibility_markdown(report: Dict[str, Any], *, lang: str = "en") -> str:
    if lang != "en":
        lang = "en"
    lines = [
        "#### Cross-system compatibility (rule-based)",
        "_Incompatible = same-stack epitaxy only. Standalone GeSn or commercial III-V routes are NOT rejected._",
        "",
    ]
    ok_pairs = report.get("compatible_pairs") or []
    bad_pairs = report.get("incompatible_pairs") or []
    if ok_pairs:
        lines.append("**May combine (oxide passivation / same family only):**")
        for p in ok_pairs[:6]:
            fams = p.get("families") or []
            if FAMILY_2D in fams or FAMILY_MXENE in fams:
                continue
            lines.append(
                f"- `{p.get('system_a')}` + `{p.get('system_b')}` "
                f"({', '.join(fams)})"
            )
    if bad_pairs:
        lines.append("\n**Do not co-integrate (reject for synthesis):**")
        for p in bad_pairs[:6]:
            lines.append(
                f"- ✗ `{p.get('system_a')}` + `{p.get('system_b')}` — "
                f"{p.get('reason')}"
            )
    if not ok_pairs and not bad_pairs:
        lines.append("_No multi-family anchor pairs to assess._")
    return "\n".join(lines)


def filter_analog_by_compatibility(
    candidates: Sequence[dict],
    evidence: Sequence[dict],
) -> List[dict]:
    """剔除与已知锚点材料族明显不兼容的类比候选。"""
    anchor_fams: Set[str] = set()
    for row in evidence:
        anchor_fams.update(families_from_row(row))
    if not anchor_fams:
        return list(candidates)

    kept: List[dict] = []
    for cand in candidates:
        cfams = families_from_row(cand)
        ok = True
        for af in anchor_fams:
            for cf in cfams:
                if not pair_compatible(af, cf):
                    ok = False
                    break
            if not ok:
                break
        if ok:
            kept.append(cand)
    return kept
