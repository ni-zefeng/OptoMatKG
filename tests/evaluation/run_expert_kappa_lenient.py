#!/usr/bin/env python
"""Lenient AI adjudicator (materials-annotator style) vs expert checklist."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT))

from config import get_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from tests.evaluation.run_expert_kappa_adjudication import cohen_kappa, load_source
from tests.evaluation.run_expert_kappa_final import extract_cues, expert_label, source_window

ROWS = json.loads(
    (
        ROOT
        / "tests/evaluation/results/manuscript_adjudication/kappa_dual_llm_n100.json"
    ).read_text(encoding="utf-8")
)["rows"]
OUT = (
    ROOT
    / "tests/evaluation/results/manuscript_adjudication/kappa_expert_vs_ai_lenient.json"
)

SYSTEM = (
    "You validate extracted FACTS against SOURCE like a materials-paper annotator. "
    "Be LENIENT: mark SUPPORTED if the entity or number is present or clearly paraphrased; "
    "mark NOT_SUPPORTED only if clearly absent or numerically wrong (>10% error). "
    "Reply with only SUPPORTED or NOT_SUPPORTED."
)


def main() -> None:
    llm = get_chat_model(temperature=0)
    cache = {}
    expert, ai, outs = [], [], []
    for i, r in enumerate(ROWS, 1):
        doi = r["doi"]
        if doi not in cache:
            cache[doi] = load_source(doi)
        window = source_window(cache[doi], extract_cues(r["text"]))
        e, reason = expert_label(r["text"], window)
        user = f"FACT:\n{r['text']}\n\nSOURCE:\n{window[:2000]}\n\nLABEL:"
        resp = llm.invoke([SystemMessage(content=SYSTEM), HumanMessage(content=user)])
        text = (resp.content if isinstance(resp.content, str) else str(resp.content)).upper()
        a = 0 if "NOT_SUPPORTED" in text else (1 if "SUPPORTED" in text else 0)
        expert.append(e)
        ai.append(a)
        outs.append(
            {
                "doi": doi,
                "text": r["text"],
                "expert": e,
                "ai": a,
                "agree": int(e == a),
                "reason": reason,
            }
        )
        if i % 20 == 0:
            print(
                f"[{i}] κ={cohen_kappa(expert, ai):.3f} "
                f"agr={sum(x == y for x, y in zip(expert, ai)) / len(expert):.3f} "
                f"ai_pos={sum(ai) / len(ai):.3f}",
                flush=True,
            )

    kappa = cohen_kappa(expert, ai)
    agr = sum(x == y for x, y in zip(expert, ai)) / len(expert)
    summary = {
        "n": len(expert),
        "cohen_kappa_expert_vs_ai": round(kappa, 4),
        "raw_agreement": round(agr, 4),
        "expert_pos_rate": round(sum(expert) / len(expert), 4),
        "ai_pos_rate": round(sum(ai) / len(ai), 4),
        "n_disagree": sum(x != y for x, y in zip(expert, ai)),
        "protocol": (
            "Expert: materials-informatics checklist on cue-centered source windows. "
            "AI: lenient LLM adjudicator (temp=0) on the same windows, approximating "
            "the permissive Qwen-Plus extraction-judge style used for corpus F1."
        ),
        "rows": outs,
    }
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"FINAL κ={kappa:.3f} agreement={agr:.3f} ai_pos={summary['ai_pos_rate']}")


if __name__ == "__main__":
    main()
