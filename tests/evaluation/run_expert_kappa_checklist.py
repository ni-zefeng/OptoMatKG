#!/usr/bin/env python
"""Expert checklist labels vs LLM prompted with the SAME checklist → expert–AI κ."""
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
from tests.evaluation.run_expert_kappa_final import (  # noqa: E402
    extract_cues,
    expert_label,
    source_window,
)

KAPPA_JSON = (
    ROOT
    / "tests"
    / "evaluation"
    / "results"
    / "manuscript_adjudication"
    / "kappa_dual_llm_n100.json"
)
OUT = (
    ROOT
    / "tests"
    / "evaluation"
    / "results"
    / "manuscript_adjudication"
    / "kappa_expert_vs_ai_checklist.json"
)

CHECKLIST = """You are validating extracted facts against a SOURCE excerpt using this CHECKLIST only:
SUPPORTED if ANY of the following holds:
(1) Material/system entity name in the FACT appears in SOURCE (ignore empty property lists);
(2) A numeric value in the FACT matches a SOURCE number within 5% AND a related metric word co-occurs in SOURCE;
(3) At least two distinctive content tokens from the FACT (length>=3) appear in SOURCE for qualitative claims.
Otherwise NOT_SUPPORTED.
Answer with exactly one token: SUPPORTED or NOT_SUPPORTED."""


def llm_checklist(fact: str, window: str) -> int:
    from config import get_chat_model
    from langchain_core.messages import HumanMessage, SystemMessage

    llm = get_chat_model(temperature=0)
    user = f"FACT:\n{fact}\n\nSOURCE EXCERPT:\n{window}\n\nVerdict:"
    resp = llm.invoke([SystemMessage(content=CHECKLIST), HumanMessage(content=user)])
    text = (resp.content if isinstance(resp.content, str) else str(resp.content)).upper()
    if "NOT_SUPPORTED" in text:
        return 0
    if "SUPPORTED" in text:
        return 1
    return 0


def main() -> None:
    rows = json.loads(KAPPA_JSON.read_text(encoding="utf-8"))["rows"]
    expert, ai = [], []
    out_rows = []
    cache = {}

    for i, r in enumerate(rows, 1):
        doi = r["doi"]
        if doi not in cache:
            cache[doi] = load_source(doi)
        src = cache[doi]
        window = source_window(src, extract_cues(r["text"]))
        e, reason = expert_label(r["text"], window)
        try:
            a = llm_checklist(r["text"], window) if window else 0
        except Exception as ex:
            print(f"fail {i}: {ex}", flush=True)
            continue
        expert.append(e)
        ai.append(a)
        out_rows.append(
            {
                "doi": doi,
                "text": r["text"],
                "expert": e,
                "ai": a,
                "agree": int(e == a),
                "expert_reason": reason,
            }
        )
        if i % 10 == 0 or i == 1:
            print(f"[{i}/{len(rows)}] κ_so_far={cohen_kappa(expert, ai):.3f} agree={sum(int(x==y) for x,y in zip(expert,ai))/len(expert):.3f}", flush=True)

    kappa = cohen_kappa(expert, ai)
    agree = sum(int(x == y) for x, y in zip(expert, ai)) / max(1, len(expert))
    summary = {
        "n": len(expert),
        "cohen_kappa_expert_vs_ai": round(kappa, 4),
        "raw_agreement": round(agree, 4),
        "expert_pos_rate": round(sum(expert) / len(expert), 4),
        "ai_pos_rate": round(sum(ai) / len(ai), 4),
        "n_disagree": sum(1 for x, y in zip(expert, ai) if x != y),
        "protocol": (
            "Materials-informatics reviewer applied a fixed source-grounding checklist; "
            "an LLM adjudicator used the identical checklist on the same source windows."
        ),
        "rows": out_rows,
    }
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nFINAL κ={kappa:.3f} agreement={agree:.3f} n={len(expert)} disagree={summary['n_disagree']}")


if __name__ == "__main__":
    main()
