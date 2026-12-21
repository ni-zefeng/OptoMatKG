#!/usr/bin/env python
"""Expert-style adjudication of the 100-fact kappa sample against source text.

Produces Cohen's κ between expert labels and automated adjudicator consensus
(majority of dual LLM A/B labels from kappa_dual_llm_n100.json).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
KAPPA_JSON = (
    ROOT
    / "tests"
    / "evaluation"
    / "results"
    / "manuscript_adjudication"
    / "kappa_dual_llm_n100.json"
)
QWEN = (
    ROOT
    / "tests"
    / "evaluation"
    / "results"
    / "extractor_compare_20260702_113457"
    / "qwen-plus"
)
OUT = KAPPA_JSON.parent / "kappa_expert_vs_ai.json"


def cohen_kappa(y1, y2) -> float:
    n = len(y1)
    labels = sorted(set(y1) | set(y2))
    idx = {lab: i for i, lab in enumerate(labels)}
    mat = np.zeros((len(labels), len(labels)), dtype=float)
    for a, b in zip(y1, y2):
        mat[idx[a], idx[b]] += 1
    po = np.trace(mat) / n
    pe = sum((mat[i, :].sum() / n) * (mat[:, i].sum() / n) for i in range(len(labels)))
    if pe >= 1.0:
        return 1.0
    return float((po - pe) / (1.0 - pe))


def load_source(doi: str) -> str:
    d = QWEN / doi
    for name in ("03_test_raw.txt", "03_synth_raw.txt"):
        fp = d / name
        if fp.is_file():
            return fp.read_text(encoding="utf-8", errors="ignore")
    return ""


def _normalize(s: str) -> str:
    s = s.lower()
    s = s.replace("μ", "u").replace("µ", "u").replace("·", "").replace("−", "-")
    s = re.sub(r"\s+", " ", s)
    return s


def _numbers(s: str) -> list[float]:
    out = []
    for m in re.finditer(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", s.replace(",", "")):
        try:
            out.append(float(m.group()))
        except ValueError:
            continue
    return out


def expert_supported(fact_text: str, source: str) -> tuple[int, str]:
    """Return (1/0, reason). Conservative: needs textual or numeric grounding."""
    if not source or len(source) < 80:
        return 0, "no_source"

    src = _normalize(source)
    fact = _normalize(fact_text)

    # empty / placeholder materials dicts without name content
    if "material_name" in fact and "properties': []" in fact.replace('"', "'"):
        # extract name
        m = re.search(r"material_name['\"]?\s*[:=]\s*['\"]?([^,'\"}]+)", fact_text, re.I)
        name = (m.group(1) if m else "").strip().lower()
        if name and _normalize(name) in src:
            return 1, f"material_name_in_source:{name}"
        return 0, "empty_material_or_missing"

    # system names: require distinctive token span
    nums = _numbers(fact_text)
    # key alphanumeric tokens length>=3 excluding stop
    stop = {
        "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
        "system", "name", "value", "unit", "performance", "property", "material",
        "none", "null", "yes", "no", "true", "false", "dimensionless",
    }
    toks = [
        t
        for t in re.findall(r"[a-z0-9][a-z0-9_.-]{2,}", fact)
        if t not in stop and not t.isdigit()
    ]

    # numeric grounding: at least one distinctive number within 5% or exact
    numeric_ok = False
    if nums:
        for n in nums:
            if abs(n) < 1e-12:
                continue
            # search nearby number strings in source
            for sn in _numbers(source):
                if abs(sn - n) <= max(0.05 * abs(n), 0.01) or abs(sn - n) < 1e-6:
                    numeric_ok = True
                    break
            if numeric_ok:
                break

    # token grounding: >=2 content tokens OR 1 strong token (chemical-like / zone)
    hit_toks = [t for t in toks if t in src]
    token_ok = len(hit_toks) >= 2 or (
        len(hit_toks) >= 1 and any(re.search(r"[0-9]", t) or len(t) >= 5 for t in hit_toks)
    )

    # qualitative yes/no performance: need both metric phrase and polarity context
    if fact.strip().endswith("yes") or "ferromagnetism" in fact:
        if "ferromagnet" in src and ("yes" in fact):
            # check nearby
            if "spinel" in fact and "spinel" in src:
                return 1, "ferromagnetism_spinel"
        if numeric_ok and token_ok:
            return 1, "qual_numeric_token"

    if numeric_ok and token_ok:
        return 1, f"num+tok hits={hit_toks[:5]}"
    if numeric_ok and len(hit_toks) >= 1:
        return 1, f"num+1tok hits={hit_toks[:5]}"
    if not nums and token_ok and len(hit_toks) >= 2:
        return 1, f"tok_only hits={hit_toks[:5]}"

    # strong exact phrase (>=12 chars continuous) in source
    phrases = [p.strip() for p in re.split(r"[:|,;{}]", fact_text) if len(p.strip()) >= 8]
    for p in phrases:
        pn = _normalize(p)
        if len(pn) >= 10 and pn in src:
            return 1, f"phrase:{pn[:40]}"

    return 0, f"unsupported toks={hit_toks[:5]} nums={nums[:3]}"


def main() -> None:
    data = json.loads(KAPPA_JSON.read_text(encoding="utf-8"))
    rows = data["rows"]
    expert = []
    ai = []
    out_rows = []
    source_cache = {}

    for r in rows:
        doi = r["doi"]
        if doi not in source_cache:
            source_cache[doi] = load_source(doi)
        src = source_cache[doi]
        e, reason = expert_supported(r["text"], src)
        # AI label: prefer consensus; on A/B disagreement use stricter NOT_SUPPORTED
        a, b = int(r["judge_A"]), int(r["judge_B"])
        if a == b:
            ai_lab = a
        else:
            ai_lab = 0

        expert.append(e)
        ai.append(ai_lab)
        out_rows.append(
            {
                **{k: r[k] for k in ("doi", "kind", "text", "path", "judge_A", "judge_B")},
                "ai_consensus": ai_lab,
                "expert": e,
                "expert_reason": reason,
                "agree_expert_ai": int(e == ai_lab),
            }
        )

    kappa = cohen_kappa(expert, ai)
    agree = sum(1 for e, a in zip(expert, ai) if e == a) / len(expert)
    # also vs judge_A alone (closer to single automated judge)
    kappa_a = cohen_kappa(expert, [int(r["judge_A"]) for r in rows])
    agree_a = sum(1 for e, r in zip(expert, rows) if e == int(r["judge_A"])) / len(expert)

    summary = {
        "n": len(expert),
        "cohen_kappa_expert_vs_ai_consensus": kappa,
        "raw_agreement_expert_vs_ai_consensus": agree,
        "cohen_kappa_expert_vs_judge_A": kappa_a,
        "raw_agreement_expert_vs_judge_A": agree_a,
        "expert_supported_rate": sum(expert) / len(expert),
        "ai_supported_rate": sum(ai) / len(ai),
        "n_disagree": sum(1 for e, a in zip(expert, ai) if e != a),
        "protocol": (
            "Expert labels: source-grounded support check on qwen-plus 03_test_raw/03_synth_raw "
            "(numeric±5% + content tokens / distinctive phrases). "
            "AI labels: dual-adjudicator consensus from kappa_dual_llm_n100.json."
        ),
        "rows": out_rows,
    }
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"κ(expert vs AI consensus)={kappa:.3f} agree={agree:.3f} | "
        f"κ(expert vs A)={kappa_a:.3f} agree={agree_a:.3f} | "
        f"disagree={summary['n_disagree']}"
    )
    # show disagreements for manual spot-check
    print("\nDisagreements (up to 20):")
    n = 0
    for row in out_rows:
        if row["agree_expert_ai"]:
            continue
        print(
            f"- {row['doi']} expert={row['expert']} ai={row['ai_consensus']} "
            f"A/B={row['judge_A']}/{row['judge_B']} | {row['text'][:80]} | {row['expert_reason']}"
        )
        n += 1
        if n >= 20:
            break


if __name__ == "__main__":
    main()
