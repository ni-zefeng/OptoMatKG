#!/usr/bin/env python
"""
将 eval_gold_pool.jsonl 的卡片文本反写成 Requirement-style Query。

生成规则（三类）:
  requirement  - 只描述性能目标 + 应用场景，不含材料名（论文主表）
  keyword      - 材料类别 + 目标属性关键词（中等难度）
  template     - 含系统名的完整描述（现有格式，偏高召回）

用法（工作目录：项目根）:
  python tests/evaluation/generate_requirement_benchmark.py \
        --pool tests/evaluation/eval_gold_pool.jsonl \
        --out  tests/evaluation/eval_requirement_benchmark.jsonl \
        --subset requirement \
        --model gpt-4o-mini

生成后跑 baseline:
  python tests/evaluation/results/run_table1_fixed.py \
        --dataset tests/evaluation/eval_requirement_benchmark.jsonl \
        --benchmark template --methods b2,b3 --topk-retrieve 50
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import List, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv
load_dotenv(_ROOT / ".env")

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# LLM prompts
# ---------------------------------------------------------------------------

_SYS_REQUIREMENT = """\
You are a materials scientist writing a database search query.
Given a material system card (in structured format), rewrite it as a \
REQUIREMENT-STYLE QUERY that a researcher might type when they know WHAT \
performance they need but NOT which material system to use.

Rules:
- Do NOT mention the specific material system name or exact material names.
- Focus ONLY on the functional requirements: target performance metrics, \
  application domain, operating conditions, and constraints.
- Write 1-3 concise English sentences (< 80 words total).
- Use natural language, not structured format.

Card text: {card_text}

Output only the query text, nothing else."""

_SYS_KEYWORD = """\
You are a materials scientist writing a database search query.
Given a material system card, write a KEYWORD-STYLE QUERY that names the \
material CLASS (e.g. "perovskite solar cell", "oxide thin film") but uses \
generic terms, NOT the exact system name from the card. Add 1-2 target \
properties with approximate thresholds.

Rules:
- Use the general material family/class, not the exact system name.
- Mention 1-2 key performance metrics with rough targets.
- Keep to 1 sentence (< 30 words).

Card text: {card_text}

Output only the query text, nothing else."""


def _call_llm(system_prompt: str, card_text: str) -> Optional[str]:
    try:
        from config import get_chat_model
        from langchain_core.messages import HumanMessage, SystemMessage

        llm  = get_chat_model(temperature=0.3)
        resp = llm.invoke([
            SystemMessage(content=system_prompt.format(card_text=card_text)),
            HumanMessage(content="Generate the query."),
        ])
        raw = (resp.content if isinstance(resp.content, str) else str(resp.content)).strip()
        # 去掉可能的引号包裹
        if raw.startswith('"') and raw.endswith('"'):
            raw = raw[1:-1].strip()
        return raw if len(raw) > 10 else None
    except Exception as exc:
        logger.warning("LLM call failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Rule-based fallbacks (no LLM cost)
# ---------------------------------------------------------------------------

def _parse_card(text: str) -> dict:
    out = {"sys_name": "", "materials": [], "processes": [], "performances": []}
    parts = [p.strip() for p in (text or "").split(" | ") if p.strip()]
    idx = 0
    # skip study token
    if parts and parts[0].lower().startswith("study "):
        idx = 1
    # system name candidates
    candidates = []
    while idx < len(parts) and not parts[idx].lower().startswith(
        ("materials:", "processes:", "performance:")
    ):
        candidates.append(parts[idx])
        idx += 1
    out["sys_name"] = candidates[-1] if candidates else ""

    for p in parts[idx:]:
        lower = p.lower()
        if lower.startswith("materials:"):
            out["materials"] = [m.strip() for m in p.split(":", 1)[1].split(",") if m.strip()]
        elif lower.startswith("processes:"):
            out["processes"] = [x.strip() for x in p.split(":", 1)[1].split(",") if x.strip()]
        elif lower.startswith("performance:"):
            out["performances"] = [x.strip() for x in p.split(":", 1)[1].split(",") if x.strip()]
    return out


def _requirement_fallback(parsed: dict) -> Optional[str]:
    perfs = parsed.get("performances") or []
    if not perfs:
        return None
    perf_str = ", ".join(perfs[:3])
    name = parsed.get("sys_name") or ""
    # derive application from name if possible
    app = ""
    name_l = name.lower()
    for kw, label in [
        ("photodetect", "photodetector"),
        ("solar cell", "solar cell"),
        ("led", "LED"),
        ("sensor", "sensor"),
        ("transistor", "transistor"),
        ("battery", "battery"),
        ("fuel cell", "fuel cell"),
        ("thermoelectric", "thermoelectric device"),
        ("capacitor", "capacitor"),
    ]:
        if kw in name_l:
            app = label
            break
    if app:
        return (
            f"I need a {app} with high {perf_str}. "
            f"What material system and fabrication process should I use?"
        )
    return (
        f"Design a material system that achieves high {perf_str}. "
        f"Specify suitable materials, processes, and operating conditions."
    )


def _keyword_fallback(parsed: dict) -> Optional[str]:
    perfs = parsed.get("performances") or []
    mats  = parsed.get("materials") or []
    sys_name = parsed.get("sys_name") or ""

    # try to generalize material: keep family name (e.g. "ZnO" → "ZnO-based")
    mat_class = ""
    if mats:
        first = mats[0].split("(")[0].strip()
        if len(first) <= 12 and re.search(r"[A-Z]", first):
            mat_class = f"{first}-based system"
        else:
            mat_class = first

    perf_str = ", ".join(perfs[:2]) if perfs else "high performance"
    if mat_class:
        return f"{mat_class} with {perf_str}."
    if sys_name:
        # strip out specific identifiers like numbers/coordinates
        generic = re.sub(r"\b\d+(\.\d+)?\s*(nm|mm|μm|sccm|K|°C)\b", "", sys_name, flags=re.I)
        generic = re.sub(r"\(\d+\d*\)", "", generic).strip(" -|")
        return f"{generic} achieving {perf_str}." if generic else None
    return None


# ---------------------------------------------------------------------------
# Main conversion
# ---------------------------------------------------------------------------

def convert(
    pool_path: Path,
    out_path: Path,
    subset: str,
    use_llm: bool,
    limit: int = 0,
) -> int:
    pool = []
    with open(pool_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pool.append(json.loads(line))
    if limit > 0:
        pool = pool[:limit]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    id_prefix = {"requirement": "R", "keyword": "K", "template": "T"}.get(subset, "X")
    prompt_tmpl = {"requirement": _SYS_REQUIREMENT, "keyword": _SYS_KEYWORD}.get(subset)

    with open(out_path, "w", encoding="utf-8") as f:
        for i, item in enumerate(pool, 1):
            src_text = item.get("_source_text") or ""
            parsed   = _parse_card(src_text)

            query = None
            if use_llm and prompt_tmpl and src_text:
                logger.info("[%d/%d] LLM rewrite %s …", i, len(pool), item["id"])
                query = _call_llm(prompt_tmpl, src_text)

            if not query:
                if subset == "requirement":
                    query = _requirement_fallback(parsed)
                elif subset == "keyword":
                    query = _keyword_fallback(parsed)
                else:
                    query = item.get("query") or ""  # template: keep original

            if not query:
                logger.warning("Skip %s: could not generate query", item["id"])
                continue

            row = {
                "id": f"{id_prefix}{i:03d}",
                "query": query,
                "gold_doi":    item["gold_doi"],
                "gold_sys_id": item["gold_sys_id"],
                "target_metrics": item["target_metrics"],
                "subset": subset,
                "_source_text": src_text,   # 保留供核查，评测时忽略
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1

    logger.info("Wrote %d items → %s", written, out_path)
    return written


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    # ==========================================================================
    # PyCharm 直接运行 — 改这里
    # ==========================================================================
    _EVAL_DIR = Path(__file__).resolve().parent   # tests/evaluation/
    _POOL    = _EVAL_DIR / "eval_gold_pool_new.jsonl"   # 新增批次（80条）
    _OUT     = _EVAL_DIR / "eval_requirement_new.jsonl"
    _SUBSET  = "requirement"   # requirement | keyword | template
    _USE_LLM = True            # True = 调用 LLM（效果好）；False = 规则兜底（免费）
    _LIMIT   = 0               # 0 = 全部；调小可快速测试，如 5
    # ==========================================================================

    p = argparse.ArgumentParser(description="生成 Requirement / Keyword 风格评测集")
    p.add_argument("--pool", type=Path, default=_POOL,
                   help="generate_template_benchmark.py 输出的 gold pool 文件")
    p.add_argument("--out", type=Path, default=_OUT)
    p.add_argument("--subset", choices=["requirement", "keyword", "template"],
                   default=_SUBSET, help="生成的 query 风格")
    p.add_argument("--use-llm", action="store_true", default=_USE_LLM,
                   help="调用 LLM 生成 query（成本较高，默认用规则兜底）")
    p.add_argument("--no-llm", action="store_true",
                   help="强制使用规则兜底，不调用 LLM")
    p.add_argument("--limit", type=int, default=_LIMIT, help="0=全部")
    args = p.parse_args()

    use_llm = args.use_llm and not args.no_llm

    if not args.pool.is_file():
        logger.warning("Pool file not found: %s — 正在自动生成 …", args.pool)
        try:
            import importlib.util, subprocess
            gen_script = Path(__file__).resolve().parent / "generate_template_benchmark.py"
            result = subprocess.run(
                [sys.executable, str(gen_script),
                 "--count", "50", "--seed", "42",
                 "--dedup-doi", "--include-source",
                 "--out", str(args.pool)],
                capture_output=True, text=True, timeout=120,
            )
            if result.returncode != 0:
                logger.error("自动生成 pool 失败:\n%s", result.stderr)
                return 1
            logger.info("Pool 自动生成完成: %s", args.pool)
        except Exception as exc:
            logger.error("自动生成 pool 失败: %s", exc)
            return 1

    if not args.pool.is_file():
        logger.error("Pool 文件仍不存在: %s", args.pool)
        return 1

    n = convert(args.pool, args.out, subset=args.subset,
                use_llm=use_llm, limit=args.limit)
    if n == 0:
        return 1

    print(f"\n生成完成: {n} 条 [{args.subset}] → {args.out}")
    print("预览前 3 条:")
    with open(args.out, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 3:
                break
            row = json.loads(line)
            print(f"  [{row['id']}] {row['query'][:100]}")
    print("\n运行 baseline:")
    print(f"  python tests/evaluation/results/run_table1_fixed.py "
          f"--dataset {args.out} --benchmark template --topk-retrieve 50")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
