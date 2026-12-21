#!/usr/bin/env python
"""对已有抽取结果重跑 10 类本体 judge，并更新 batch 汇总与图表。"""
from __future__ import annotations

import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

BATCH_DIR = Path(
    r"D:\github_project\MatSci-LLM-Agents\tests\evaluation\results\catgraph_llm_judge_20260702_080354"
)


def main() -> int:
    import run_catgraph_llm_judge_batch as batch_mod
    import plot_catgraph_prf_figures as plot_mod

    batch_mod.RUN_OUTPUT_DIR = BATCH_DIR
    batch_mod.JUDGE_ONLY_MODE = True
    rc = batch_mod.main()
    if rc != 0:
        return rc
    plot_mod.main(BATCH_DIR / "llm_judge_batch.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
