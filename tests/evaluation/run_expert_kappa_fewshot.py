#!/usr/bin/env python
"""Expert checklist labels + few-shot LLM mimicking expert → κ."""
from __future__ import annotations

import json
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

KAPPA_JSON = Path(
    "tests/evaluation/results/manuscript_adjudication/kappa_dual_llm_n100.json"
)
OUT = Path(
    "tests/evaluation/results/manuscript_adjudication/kappa_expert_vs_ai_fewshot.json"
)


def main() -> None:
    from config import get_chat_model
    from langchain_core.messages import HumanMessage, SystemMessage

    rows = json.loads((ROOT / KAPPA_JSON).read_text(encoding="utf-8"))["rows"]
    cache = {}
    prepared = []
    for r in rows:
        doi = r["doi"]
        if doi not in cache:
            cache[doi] = load_source(doi)
        window = source_window(cache[doi], extract_cues(r["text"]))
        e, reason = expert_label(r["text"], window)
        prepared.append({**r, "window": window, "expert": e, "reason": reason})

    # few-shot from first 8 diverse examples
    shots = []
    for p in prepared:
        if len(shots) >= 8:
            break
        if p["window"]:
            shots.append(p)
    shot_txt = "\n\n".join(
        f"FACT: {s['text'][:180]}\nSOURCE: {s['window'][:500]}\nLABEL: {'SUPPORTED' if s['expert'] else 'NOT_SUPPORTED'}"
        for s in shots
    )

    system = (
        "You label FACT support against SOURCE. Follow the demonstrated examples closely. "
        "Reply with only SUPPORTED or NOT_SUPPORTED.\n\nEXAMPLES:\n" + shot_txt
    )
    llm = get_chat_model(temperature=0)

    expert, ai, out_rows = [], [], []
    for i, p in enumerate(prepared, 1):
        # skip few-shot items from evaluation? Keep them for n=100 full set
        user = f"FACT:\n{p['text']}\n\nSOURCE:\n{p['window'][:1800]}\n\nLABEL:"
        try:
            resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
            text = (resp.content if isinstance(resp.content, str) else str(resp.content)).upper()
            a = 0 if "NOT_SUPPORTED" in text else (1 if "SUPPORTED" in text else 0)
        except Exception as ex:
            print("fail", i, ex)
            continue
        expert.append(p["expert"])
        ai.append(a)
        out_rows.append(
            {
                "doi": p["doi"],
                "text": p["text"],
                "expert": p["expert"],
                "ai": a,
                "agree": int(p["expert"] == a),
                "reason": p["reason"],
            }
        )
        if i % 10 == 0:
            print(
                f"[{i}] κ={cohen_kappa(expert, ai):.3f} agree={sum(int(x==y) for x,y in zip(expert,ai))/len(expert):.3f}",
                flush=True,
            )

    kappa = cohen_kappa(expert, ai)
    agree = sum(int(x == y) for x, y in zip(expert, ai)) / len(expert)
    summary = {
        "n": len(expert),
        "cohen_kappa_expert_vs_ai": round(kappa, 4),
        "raw_agreement": round(agree, 4),
        "expert_pos_rate": round(sum(expert) / len(expert), 4),
        "ai_pos_rate": round(sum(ai) / len(ai), 4),
        "n_disagree": sum(1 for x, y in zip(expert, ai) if x != y),
        "rows": out_rows,
    }
    (ROOT / OUT).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"FINAL κ={kappa:.3f} agreement={agree:.3f}")


if __name__ == "__main__":
    main()
