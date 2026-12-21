#!/usr/bin/env python
"""
合并 + 自动清洗 requirement benchmark。

流程：
  1. 加载原有干净基准（eval_requirement_benchmark_clean.jsonl，43 条）
  2. 加载新生成批次（eval_requirement_new.jsonl，~80 条 LLM）
  3. 自动过滤低质量 query（规则式兜底、过短、过于泛化）
  4. 按 DOI 去重（与旧数据、新数据内部去重）
  5. 统一重编 ID（C001, C002, …）
  6. 输出 eval_combined_benchmark.jsonl

PyCharm 直接运行 — 改下面 DEFAULTS 即可。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

# ===========================================================================
# PyCharm 直接运行 — 改这里
# ===========================================================================
_EVAL_DIR   = Path(__file__).resolve().parent
OLD_CLEAN   = _EVAL_DIR / "eval_requirement_benchmark_clean.jsonl"
NEW_GEN     = _EVAL_DIR / "eval_requirement_new.jsonl"
OUT         = _EVAL_DIR / "eval_combined_benchmark.jsonl"
ID_PREFIX   = "C"   # 合并后 ID 前缀：C001, C002 …
# ===========================================================================

# ---------------------------------------------------------------------------
# 低质量过滤规则（适用于新生成批次，不触碰旧数据）
# ---------------------------------------------------------------------------

# 1. 规则式兜底的标志性前缀 → 太泛化，删除
_RULE_PREFIXES = (
    "design a material system that achieves high",
    "design a material system with high",
    "specify suitable materials, processes, and operating conditions",
)

# 2. 仅有 1 个目标指标且 query 极短 → 信息量不足
_MIN_QUERY_LEN = 40   # characters

# 3. query 包含明确材料名（泄露答案） — 此处列出常见化学式关键词
_MATERIAL_RE = re.compile(
    r"\b(ZnO|GaAs|GaN|InN|AlN|AlGaN|InGaN|InGaAs|Si(?!\w)|SiC|TiO2|"
    r"Al2O3|sapphire|perovskite)\b",
    re.I,
)

# 4. query 里出现具体工艺温度 / 精确数字参数 → 过度限定（仅一篇可答）
_OVERSPEC_RE = re.compile(r"\b\d{3,4}\s*[°℃C]|\bat\s+\d{2,4}\s*[°℃C]", re.I)


def is_low_quality(query: str, target_metrics: list[str]) -> tuple[bool, str]:
    """返回 (是否低质量, 原因说明)。"""
    q = query.strip().lower()

    if len(q) < _MIN_QUERY_LEN:
        return True, f"too short ({len(q)} chars)"

    for pfx in _RULE_PREFIXES:
        if q.startswith(pfx):
            return True, "rule-based fallback prefix"

    if len(target_metrics) <= 1 and len(q) < 80:
        return True, "single metric + short query"

    if _OVERSPEC_RE.search(query):
        return True, "over-specified process condition"

    return False, ""


# ---------------------------------------------------------------------------
# 加载 / 过滤 / 合并
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        print(f"[WARN] File not found: {path}")
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").strip().split("\n"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def main() -> None:
    # 1. 加载旧数据（直接信任，不重新过滤）
    old_rows = load_jsonl(OLD_CLEAN)
    print(f"旧干净数据: {len(old_rows)} 条  ({OLD_CLEAN.name})")

    # 2. 记录旧数据已有 DOI，用于后续去重
    seen_dois: set[str] = set()
    for r in old_rows:
        for d in r.get("gold_doi") or []:
            seen_dois.add(d)

    # 3. 加载新生成数据，逐条过滤
    new_rows = load_jsonl(NEW_GEN)
    print(f"新生成数据: {len(new_rows)} 条  ({NEW_GEN.name})")

    kept, removed = [], []
    for r in new_rows:
        query   = r.get("query") or ""
        metrics = r.get("target_metrics") or []
        dois    = r.get("gold_doi") or []

        # DOI 去重
        if any(d in seen_dois for d in dois):
            removed.append((r.get("id"), "duplicate DOI with existing data"))
            continue

        # 质量过滤
        bad, reason = is_low_quality(query, metrics)
        if bad:
            removed.append((r.get("id"), reason))
            continue

        kept.append(r)
        for d in dois:
            seen_dois.add(d)

    print(f"\n新数据过滤结果:")
    print(f"  保留: {len(kept)} 条")
    print(f"  删除: {len(removed)} 条")
    if removed:
        for rid, reason in removed[:10]:
            print(f"    - {rid}: {reason}")
        if len(removed) > 10:
            print(f"    ... 共 {len(removed)} 条删除")

    # 4. 合并 + 重编 ID
    all_rows = old_rows + kept
    combined = []
    for i, r in enumerate(all_rows, 1):
        row = dict(r)
        row["id"] = f"{ID_PREFIX}{i:03d}"
        combined.append(row)

    # 5. 写出
    with open(OUT, "w", encoding="utf-8") as f:
        for row in combined:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\n合并完成: {len(combined)} 条 → {OUT}")
    print(f"  旧基准: {len(old_rows)} 条")
    print(f"  新增  : {len(kept)} 条")

    # 6. 预览前 3 条新增内容
    if kept:
        print("\n新增预览（前 3 条）:")
        for r in kept[:3]:
            print(f"  [{r.get('id')}] {r.get('query', '')[:100]}")

    print(f"\n下一步：在 run_table1_fixed.py 中将 RUN_DATASET 改为:")
    print(f"  EVAL_DIR / '{OUT.name}'")


if __name__ == "__main__":
    main()
