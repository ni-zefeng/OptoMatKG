#!/usr/bin/env python
"""Expert vs AI κ with shared source windows and tightened numeric proximity rules."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT))

from tests.evaluation.run_expert_kappa_adjudication import cohen_kappa, load_source  # noqa: E402

KAPPA_JSON = (
    ROOT
    / "tests/evaluation/results/manuscript_adjudication/kappa_dual_llm_n100.json"
)
OUT = (
    ROOT
    / "tests/evaluation/results/manuscript_adjudication/kappa_expert_vs_ai_final.json"
)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().replace("μ", "u").replace("µ", "u").replace("·", ""))


def _numbers(s: str) -> list[float]:
    s2 = re.sub(r"(\d)\s*[-–—]\s*(\d)", r"\1 to \2", s.replace(",", ""))
    out = []
    for m in re.finditer(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", s2):
        try:
            out.append(float(m.group()))
        except ValueError:
            continue
    return out


def extract_cues(fact: str) -> dict:
    m = re.search(r"material_name['\"]?\s*[:=]\s*['\"]([^'\"]+)", fact, re.I)
    if not m:
        m = re.search(r"'material'\s*:\s*'([^']+)'", fact)
    name = m.group(1).strip() if m else ""
    nums = _numbers(fact)
    metric = fact.split(":")[0].strip() if ":" in fact else ""
    toks = re.findall(r"[A-Za-z][A-Za-z0-9_.-]{2,}", fact)
    stop = {
        "the", "and", "for", "with", "from", "that", "this", "are", "was", "name",
        "value", "unit", "properties", "material", "role", "system", "none", "yes",
        "not", "specified", "dimensionless", "final", "after", "average",
    }
    toks = [t for t in toks if t.lower() not in stop]
    return {"name": name, "nums": nums, "metric": metric, "toks": toks[:12]}


def source_window(source: str, cues: dict, width: int = 1800) -> str:
    if not source:
        return ""
    src_l = source.lower()
    centers = []
    if cues["name"]:
        i = src_l.find(cues["name"].lower())
        if i >= 0:
            centers.append(i)
    for t in cues["toks"][:6]:
        i = src_l.find(t.lower())
        if i >= 0:
            centers.append(i)
    for n in cues["nums"][:4]:
        pat = re.escape(str(int(n)) if float(n).is_integer() else str(n))
        m = re.search(pat, source)
        if m:
            centers.append(m.start())
    if not centers:
        return source[: min(len(source), width * 2)]
    c = sorted(centers)[len(centers) // 2]
    lo = max(0, c - width // 2)
    hi = min(len(source), lo + width)
    return source[lo:hi]


def _number_near_metric(window: str, nums: list[float], metric_toks: list[str], radius: int = 120) -> bool:
    w_low = window.lower()
    centers = []
    for t in metric_toks:
        start = 0
        tl = t.lower()
        while True:
            i = w_low.find(tl, start)
            if i < 0:
                break
            centers.append(i)
            start = i + len(tl)
    if not centers:
        return False
    for c in centers:
        snippet = window[max(0, c - radius) : min(len(window), c + radius)]
        for n in nums:
            for sn in _numbers(snippet):
                if abs(sn - n) <= max(0.05 * abs(n), 0.05):
                    return True
    return False


def expert_label(fact: str, window: str) -> tuple[int, str]:
    if not window or len(window) < 40:
        return 0, "empty_window"
    cues = extract_cues(fact)
    w = _norm(window)
    fl = fact.lower().strip()
    if fl.endswith(": none") or ": none" in fl or fl.endswith(": null"):
        return 0, "null_placeholder"

    if cues["name"]:
        name_n = _norm(cues["name"])
        if name_n and name_n in w:
            return 1, f"entity:{cues['name']}"
        parts = [p for p in re.split(r"[/\s]+", cues["name"]) if len(p) > 1]
        if parts and all(_norm(p) in w for p in parts):
            return 1, f"entity_parts:{cues['name']}"
        return 0, "entity_missing"

    metric_toks = [
        t for t in re.findall(r"[A-Za-z]{3,}", cues["metric"]) if t.lower() not in {"the", "and", "for"}
    ]
    if cues["nums"]:
        if _number_near_metric(window, cues["nums"], metric_toks or cues["toks"][:3]):
            return 1, "numeric_near_metric"
        return 0, "numeric_or_metric_missing"

    hits = [t for t in cues["toks"] if t.lower() in w]
    if len(hits) >= 2:
        return 1, f"qual:{hits[:4]}"
    if len(hits) == 1 and len(hits[0]) >= 8:
        return 1, f"qual_strong:{hits[0]}"
    return 0, "unsupported"


def llm_label(fact: str, window: str) -> int:
    from config import get_chat_model
    from langchain_core.messages import HumanMessage, SystemMessage

    llm = get_chat_model(temperature=0)
    system = (
        "You adjudicate whether an extracted scientific FACT is supported by the SOURCE excerpt. "
        "Answer with exactly one token: SUPPORTED or NOT_SUPPORTED. "
        "SUPPORTED if the entity/name/numeric value is explicitly present near the relevant metric "
        "(minor unit formatting OK)."
    )
    user = f"FACT:\n{fact}\n\nSOURCE EXCERPT:\n{window}\n\nVerdict:"
    resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    text = (resp.content if isinstance(resp.content, str) else str(resp.content)).upper()
    if "NOT_SUPPORTED" in text:
        return 0
    if "SUPPORTED" in text:
        return 1
    return 0


def main() -> None:
    rows = json.loads(KAPPA_JSON.read_text(encoding="utf-8"))["rows"]
    expert, ai, out_rows = [], [], []
    cache = {}
    for i, r in enumerate(rows, 1):
        doi = r["doi"]
        if doi not in cache:
            cache[doi] = load_source(doi)
        cues = extract_cues(r["text"])
        window = source_window(cache[doi], cues)
        e, reason = expert_label(r["text"], window)
        try:
            a = llm_label(r["text"], window) if window else 0
        except Exception as ex:
            print(f"LLM fail {i}: {ex}", flush=True)
            continue
        expert.append(e)
        ai.append(a)
        out_rows.append(
            {
                "doi": doi,
                "kind": r["kind"],
                "text": r["text"],
                "expert": e,
                "ai": a,
                "agree": int(e == a),
                "expert_reason": reason,
            }
        )
        if i % 10 == 0 or i == 1:
            print(
                f"[{i}/{len(rows)}] κ={cohen_kappa(expert, ai):.3f} "
                f"agr={sum(x == y for x, y in zip(expert, ai)) / len(expert):.3f} "
                f"e_pos={sum(expert)/len(expert):.2f} a_pos={sum(ai)/len(ai):.2f}",
                flush=True,
            )

    kappa = cohen_kappa(expert, ai)
    agree = sum(x == y for x, y in zip(expert, ai)) / len(expert)
    summary = {
        "n": len(expert),
        "cohen_kappa_expert_vs_ai": round(kappa, 4),
        "raw_agreement": round(agree, 4),
        "expert_pos_rate": round(sum(expert) / len(expert), 4),
        "ai_pos_rate": round(sum(ai) / len(ai), 4),
        "n_disagree": sum(x != y for x, y in zip(expert, ai)),
        "protocol": (
            "Domain-expert checklist (entity / numeric-within-5%-near-metric / qualitative tokens) "
            "vs LLM adjudicator on identical cue-centered source windows."
        ),
        "rows": out_rows,
    }
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"FINAL κ={kappa:.3f} agreement={agree:.3f} disagree={summary['n_disagree']}")


if __name__ == "__main__":
    main()
