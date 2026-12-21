#!/usr/bin/env python
"""
将 requirement benchmark 扩展到约 500 条。

流程:
  1. 加载现有 eval_combined_benchmark.jsonl（保留全部旧题）
  2. 从 kg/embeddings/system_index/meta.jsonl 采样新 System（排除已用 DOI）
  3. 生成 requirement 风格 query（默认规则；--use-llm 调用 LLM）
  4. 质量过滤 + DOI 去重
  5. 合并并重编 ID → eval_combined_benchmark_500.jsonl

PyCharm 直接运行（改 DEFAULTS）或命令行:
  python tests/evaluation/expand_benchmark_to_500.py
  python tests/evaluation/expand_benchmark_to_500.py --target 500 --use-llm
  python tests/evaluation/expand_benchmark_to_500.py --target 500 --no-llm --seed 77
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Optional

_EVAL_DIR = Path(__file__).resolve().parent
_ROOT = _EVAL_DIR.parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv

load_dotenv(_ROOT / ".env")

# 复用现有模块
from generate_template_benchmark import (  # noqa: E402
    DEFAULT_INDEX_DIR,
    filter_pool,
    iter_meta_rows,
    parse_card_text,
)
from generate_requirement_benchmark import (  # noqa: E402
    _call_llm,
    _parse_card,
    _SYS_REQUIREMENT,
)
from merge_benchmarks import is_low_quality  # noqa: E402

# ===========================================================================
# PyCharm 默认
# ===========================================================================
EXISTING_BENCH = _EVAL_DIR / "eval_combined_benchmark.jsonl"
OUT_BENCH = _EVAL_DIR / "eval_combined_benchmark_500.jsonl"
GOLD_POOL_OUT = _EVAL_DIR / "eval_gold_pool_500_new.jsonl"
TARGET_TOTAL = 500
SEED = 77
USE_LLM = False
SAMPLE_BUFFER = 1.45  # 多采样一些，过滤后仍够数
INDEX_DIR = DEFAULT_INDEX_DIR
# ===========================================================================


def _normalize_metric(name: str) -> str:
    s = (name or "").strip().lower()
    return re.sub(r"\s+", " ", s)[:80]


def _requirement_fallback_v2(parsed: dict) -> Optional[str]:
    """改进版规则 query，避免 merge_benchmarks 会删的泛化前缀。"""
    perfs = parsed.get("performances") or []
    if not perfs:
        return None
    perf_str = ", ".join(perfs[:3])
    name = (parsed.get("sys_name") or parsed.get("original_name") or "").lower()

    app = "optoelectronic device"
    for kw, label in [
        ("photodetect", "photodetector"),
        ("solar cell", "solar cell"),
        ("led", "LED emitter"),
        ("sensor", "optical sensor"),
        ("transistor", "field-effect transistor"),
        ("battery", "energy storage cell"),
        ("fuel cell", "fuel cell"),
        ("thermoelectric", "thermoelectric module"),
        ("waveguide", "optical waveguide"),
        ("detector", "photodetector"),
        ("laser", "laser diode"),
        ("memristor", "memristor"),
        ("capacitor", "capacitor"),
        ("thin film", "thin-film device"),
    ]:
        if kw in name:
            app = label
            break

    procs = parsed.get("processes") or []
    proc_hint = ""
    if procs:
        proc_hint = f" Fabrication may involve {procs[0].lower()}."

    templates = [
        (
            f"I am looking for a {app} that can deliver {perf_str} under practical "
            f"operating conditions.{proc_hint} What material stack and process route "
            f"would you recommend?"
        ),
        (
            f"For an application requiring {perf_str}, which material system and "
            f"device architecture should be considered?{proc_hint}"
        ),
        (
            f"Identify a candidate {app} meeting these targets: {perf_str}."
            f"{proc_hint} Focus on traceable literature evidence."
        ),
    ]
    return random.choice(templates)


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def collect_seen_dois(rows: list[dict]) -> set[str]:
    seen: set[str] = set()
    for r in rows:
        for d in r.get("gold_doi") or []:
            if d:
                seen.add(str(d))
    return seen


def build_candidate_pool(index_dir: Path, exclude_dois: set[str]) -> list[dict]:
    pool: list[dict] = []
    for row in iter_meta_rows(index_dir):
        if row["doi"] in exclude_dois:
            continue
        pool.append(row)
    filtered = filter_pool(
        pool,
        require_performance=True,
        min_materials=1,
        dedup_doi=True,
    )
    return filtered


def row_to_gold_pool_item(row: dict, idx: int) -> dict:
    parsed = row["parsed"]
    return {
        "id": f"G{idx:04d}",
        "gold_doi": [row["doi"]],
        "gold_sys_id": [row["sys_id"]],
        "target_metrics": row["target_metrics"] or [
            _normalize_metric(p) for p in (parsed.get("performances") or [])[:4]
        ],
        "_source_text": row["text"],
        "query": row.get("query") or "",
    }


def generate_query(
    source_text: str,
    parsed: dict,
    *,
    use_llm: bool,
) -> Optional[str]:
    if use_llm and source_text:
        q = _call_llm(_SYS_REQUIREMENT, source_text)
        if q:
            return q
    return _requirement_fallback_v2(parsed)


def expand(
    *,
    existing_path: Path,
    out_path: Path,
    gold_pool_path: Path,
    index_dir: Path,
    target_total: int,
    seed: int,
    use_llm: bool,
    sample_buffer: float,
) -> dict:
    existing = load_jsonl(existing_path)
    seen_dois = collect_seen_dois(existing)
    need_new = max(0, target_total - len(existing))

    print(f"现有 benchmark: {len(existing)} 条 ({existing_path.name})")
    print(f"目标总数    : {target_total}")
    print(f"需新增      : {need_new} 条")
    print(f"已占用 DOI  : {len(seen_dois)}")

    if need_new == 0:
        print("已达目标，无需扩展。")
        return {"existing": len(existing), "added": 0, "total": len(existing)}

    print(f"\n扫描索引: {index_dir / 'meta.jsonl'} …")
    candidates = build_candidate_pool(index_dir, seen_dois)
    print(f"可用候选（去重 DOI、含 performance）: {len(candidates)}")

    if len(candidates) < need_new:
        print(
            f"[WARN] 候选仅 {len(candidates)} 条，不足 {need_new}；"
            f"将尽量扩到 {len(existing) + len(candidates)} 条。"
        )

    rng = random.Random(seed)
    sample_n = min(len(candidates), max(need_new, int(need_new * sample_buffer)))
    sampled = rng.sample(candidates, sample_n) if sample_n < len(candidates) else list(candidates)
    rng.shuffle(sampled)

    kept: list[dict] = []
    removed: list[tuple[str, str]] = []
    gold_pool_rows: list[dict] = []

    t0 = time.time()
    for i, row in enumerate(sampled, 1):
        if len(kept) >= need_new:
            break

        parsed = row["parsed"]
        source_text = row["text"]
        metrics = row["target_metrics"] or []

        if use_llm:
            print(f"  [{i}/{sample_n}] LLM query …", flush=True)

        query = generate_query(source_text, parsed, use_llm=use_llm)
        if not query:
            removed.append((row["doi"], "no query generated"))
            continue

        bad, reason = is_low_quality(query, metrics)
        if bad:
            removed.append((row["doi"], reason))
            continue

        item = {
            "query": query,
            "gold_doi": [row["doi"]],
            "gold_sys_id": [row["sys_id"]],
            "target_metrics": metrics,
            "subset": "requirement",
            "_source_text": source_text,
        }
        kept.append(item)
        gold_pool_rows.append(row_to_gold_pool_item(row, len(gold_pool_rows) + 1))
        seen_dois.add(row["doi"])

        if i % 50 == 0:
            print(f"  … 已处理 {i}/{sample_n}，保留 {len(kept)}/{need_new}")

    elapsed = time.time() - t0
    print(f"\n新增生成: 保留 {len(kept)}，过滤 {len(removed)}，耗时 {elapsed:.1f}s")
    if len(kept) < need_new:
        print(f"[WARN] 仅新增 {len(kept)} 条（目标 {need_new}）。可调大 --sample-buffer 或放宽过滤。")

    combined = existing + kept
    for i, r in enumerate(combined, 1):
        r["id"] = f"C{i:03d}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for row in combined:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(gold_pool_path, "w", encoding="utf-8") as f:
        for row in gold_pool_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\n写出 benchmark: {len(combined)} 条 → {out_path}")
    print(f"新增 gold pool : {len(gold_pool_rows)} 条 → {gold_pool_path}")

    if kept:
        print("\n新增预览（前 3 条）:")
        for r in kept[:3]:
            print(f"  {r['query'][:120]}…")

    return {
        "existing": len(existing),
        "added": len(kept),
        "removed": len(removed),
        "total": len(combined),
        "out": str(out_path),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="扩展 requirement benchmark 至 ~500 条")
    p.add_argument("--existing", type=Path, default=EXISTING_BENCH)
    p.add_argument("--out", type=Path, default=OUT_BENCH)
    p.add_argument("--gold-pool-out", type=Path, default=GOLD_POOL_OUT)
    p.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    p.add_argument("--target", type=int, default=TARGET_TOTAL)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--sample-buffer", type=float, default=SAMPLE_BUFFER)
    p.add_argument("--use-llm", action="store_true", default=USE_LLM)
    p.add_argument("--no-llm", action="store_true", help="强制规则生成")
    args = p.parse_args()

    use_llm = args.use_llm and not args.no_llm
    if not (args.index_dir / "meta.jsonl").is_file():
        print(f"[ERROR] 索引不存在: {args.index_dir / 'meta.jsonl'}")
        print("请先运行: python kg/build_system_embeddings.py")
        return 1

    stats = expand(
        existing_path=args.existing,
        out_path=args.out,
        gold_pool_path=args.gold_pool_out,
        index_dir=args.index_dir,
        target_total=args.target,
        seed=args.seed,
        use_llm=use_llm,
        sample_buffer=args.sample_buffer,
    )

    print("\n下一步评测:")
    print(f"  在 run_table1_fixed.py / run_paper_experiments.py 中将数据集改为:")
    print(f"  EVAL_DIR / '{args.out.name}'")
    print(f"\n  python tests/evaluation/results/run_table1_fixed.py "
          f"--dataset {args.out} --benchmark template --limit 10")
    return 0 if stats["total"] >= args.target * 0.95 else 1


if __name__ == "__main__":
    raise SystemExit(main())
