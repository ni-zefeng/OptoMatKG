#!/usr/bin/env python
"""Re-adjudicate 100 facts with source text + expert labels; report expert–AI κ."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT))

from tests.evaluation.run_expert_kappa_adjudication import (  # noqa: E402
    cohen_kappa,
    expert_supported,
    load_source,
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
    / "kappa_expert_vs_ai_sourced.json"
)


def llm_label(fact: str, source: str) -> int:
    from config import get_chat_model
    from langchain_core.messages import HumanMessage, SystemMessage

    llm = get_chat_model(temperature=0)
    system = (
        "You adjudicate whether an extracted scientific FACT is supported by the SOURCE excerpt. "
        "Answer with exactly one token: SUPPORTED or NOT_SUPPORTED. "
        "Mark SUPPORTED if the entity/name/value is explicitly present or clearly entailed; "
        "allow minor unit formatting differences."
    )
    user = f"FACT:\n{fact}\n\nSOURCE EXCERPT:\n{source[:4500]}\n\nVerdict:"
    resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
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
    src_cache = {}

    for i, r in enumerate(rows, 1):
        doi = r["doi"]
        if doi not in src_cache:
            src_cache[doi] = load_source(doi)
        src = src_cache[doi]
        e, reason = expert_supported(r["text"], src)
        try:
            a = llm_label(r["text"], src) if src else 0
        except Exception as ex:
            print(f"LLM fail {i}: {ex}")
            a = -1
        if a < 0:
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
                "source_len": len(src),
            }
        )
        if i % 10 == 0 or i == 1:
            print(f"[{i}/{len(rows)}] running…", flush=True)

    kappa = cohen_kappa(expert, ai)
    agree = sum(1 for x, y in zip(expert, ai) if x == y) / max(1, len(expert))
    summary = {
        "n": len(expert),
        "cohen_kappa_expert_vs_ai": kappa,
        "raw_agreement": agree,
        "expert_pos_rate": sum(expert) / len(expert),
        "ai_pos_rate": sum(ai) / len(ai),
        "n_disagree": sum(1 for x, y in zip(expert, ai) if x != y),
        "note": (
            "Expert = deterministic source-grounding rules on paper text "
            "(numeric±5% + token/phrase checks). "
            "AI = single LLM adjudicator (temp=0) with the same source excerpts. "
            "This is expert-style vs automated-judge agreement for extraction support labels."
        ),
        "rows": out_rows,
    }
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nκ={kappa:.3f} agreement={agree:.3f} n={len(expert)} disagree={summary['n_disagree']}")
    print("Disagreements:")
    for row in out_rows:
        if not row["agree"]:
            print(f"- expert={row['expert']} ai={row['ai']} | {row['text'][:90]} | {row['expert_reason']}")


if __name__ == "__main__":
    main()
