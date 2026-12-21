#!/usr/bin/env python
"""
文献结构化抽取质量评估（实体 / 属性 / 表征 / 性能）

流程
----
  1. export_pred  — 从抽取 JSON 扁平化 → pred_items.jsonl（不含 relation）
  2. gold         — DeepSeek 读 PDF 原文，独立抽取金标准 → gold_items.jsonl
  3. eval         — pred vs gold 算 P/R/F1（按类别 + micro/macro，不含 relation）
  4. all          — 上述三步串联

PyCharm：修改下方 RUN_* 后直接 Run，无需命令行。

注意
----
  • F1≥90% 是目标阈值，不是脚本保证值；金标准质量决定上限。
  • 建议 gold 生成后人工抽检 gold_items.jsonl，再跑 eval。
  • PDF 解析需要: pip install pypdf
  • API：读取项目根目录 .env 的 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL（与 config.py 一致）
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional

EVAL_ROOT = Path(__file__).resolve().parent.parent
_PKG_DIR = Path(__file__).resolve().parent
ROOT = EVAL_ROOT.parent.parent  # MatSci-LLM-Agents 仓库根（config.py / .env）
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env", override=True)
for _pv in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_pv, None)

# 与项目 config.py 一致：API Key 来自 MatSci-LLM-Agents/.env 的 LLM_API_KEY
from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL  # noqa: E402

from extraction_metrics import (  # noqa: E402
    EXCLUDED_EVAL_CATEGORIES,
    enrich_gold_system_names,
    filter_items_for_eval,
    graph_stats_from_items,
    match_by_category,
    match_items,
    micro_macro_f1,
    passes_threshold,
    prepare_eval_sets,
    prepare_items_for_eval,
)
from extraction_schema import (  # noqa: E402
    dedupe_items,
    flatten_structured_output,
    items_from_jsonl,
    items_to_jsonl,
    load_extraction_json,
)

# =============================================================================
# PyCharm 直接运行 — 改这里
# =============================================================================
RUN_MODE = "all"           # export_pred | gold | eval | all
RUN_JSON = Path(r"D:\2025年文献\10.1002adem.201500298.json")
RUN_PDF = Path(r"D:\2025年文献\test001.pdf")
RUN_OUTPUT_DIR: Optional[Path] = None   # None → tests/evaluation/results/extraction_eval_<ts>/
RUN_GOLD_PATH: Optional[Path] = None      # eval 时可指向已有 gold_items.jsonl
RUN_PRED_PATH: Optional[Path] = None
RUN_MATCH_MODE = "fuzzy"    # fuzzy（子串匹配，默认）| exact（item_key 精确）
TARGET_F1 = 0.90
PDF_MAX_CHARS = 120_000     # PDF 送 LLM 最大字符（过长则截断+提示）
GOLD_CHUNK_CHARS = 12_000   # 分块抽取（块越小越不易截断 JSON）
GOLD_MAX_TOKENS = 8192      # LLM 输出 token 上限（4096 易截断导致 gold 为空）
# =============================================================================

GOLD_SYSTEM = """\
You are a materials-science information extraction expert.
Extract structured facts from the paper text ONLY (do not invent).
Output a JSON array; each element must match this schema:
{
  "category": "material|material_property|characterization|performance",
  "system": "investigated system / sample name as in the paper",
  "subject": "system name or material name",
  "predicate": "CONSISTS_OF|HAS_PROPERTY|HAS_CHARACTERIZATION|HAS_PERFORMANCE",
  "object": "material or metric name",
  "value": "numeric or text value if applicable",
  "unit": "unit if applicable",
  "source": "Table 1 / Figure 2c / Text description"
}
Rules:
- Do NOT output category "relation".
- material: one row per component/composition entry; do NOT put vol% on material rows—use material_property.
- material_property: subject=material or system; object=property name; include value+unit when in text.
- characterization / performance: measured metrics (density, thickness, conductivity, strength, etc.).
- Use the same system names as tables/figures (e.g. sample IDs, film stacks, alloy labels).
- PRIORITIZE composition tables and main reported properties/performance.
- Skip lengthy synthesis batch recipes in grams/mL unless in a summary table.
- Keep each response under 60 items; compact JSON only.
- Do NOT include facts absent from the provided text chunk.
Return JSON array ONLY, no markdown fences.
"""


def _read_pdf_text(pdf_path: Path, max_chars: int) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("请先安装: pip install pypdf") from exc

    reader = PdfReader(str(pdf_path))
    parts: List[str] = []
    for page in reader.pages:
        t = page.extract_text() or ""
        parts.append(t)
        if sum(len(p) for p in parts) > max_chars:
            break
    text = "\n".join(parts)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n...[truncated]..."
    return text


def _get_llm_client():
    from openai import OpenAI

    api_key = (
        LLM_API_KEY
        or os.getenv("DEEPSEEK_API_KEY")
        or os.getenv("OPENAI_API_KEY")
    )
    base_url = LLM_BASE_URL or os.getenv("DEEPSEEK_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    model = LLM_MODEL or os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    if not api_key:
        raise RuntimeError(
            f"未找到 API Key。请在 {ROOT / '.env'} 中配置 LLM_API_KEY（或 DEEPSEEK_API_KEY）"
        )
    kw: dict = {"api_key": api_key}
    if base_url:
        kw["base_url"] = base_url
    return OpenAI(**kw), model


def _parse_json_array(raw: str) -> List[dict]:
    """解析 LLM 返回的 JSON 数组；若被截断则 salvage 完整 {...} 对象。"""
    raw = (raw or "").strip()
    if not raw:
        return []

    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw).strip()

    m = re.search(r"\[.*\]", raw, re.DOTALL)
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                return [x for x in arr if isinstance(x, dict)]
        except json.JSONDecodeError:
            pass

    objs: List[dict] = []
    decoder = json.JSONDecoder()
    i = 0
    while i < len(raw):
        j = raw.find("{", i)
        if j < 0:
            break
        try:
            obj, end = decoder.raw_decode(raw[j:])
            if isinstance(obj, dict):
                objs.append(obj)
            i = j + end
        except json.JSONDecodeError:
            i = j + 1
    return objs


def _assign_item_keys(items: List[dict]) -> List[dict]:
    from extraction_schema import compute_item_key

    out: List[dict] = []
    for d in items:
        row = dict(d)
        row["item_key"] = compute_item_key(row)
        out.append(row)
    return out


def _llm_extract_gold_from_text(
    text: str,
    client,
    model: str,
    chunk_label: str = "",
    *,
    max_tokens: int = GOLD_MAX_TOKENS,
    raw_dump_path: Optional[Path] = None,
    system_hints: Optional[List[str]] = None,
) -> List[dict]:
    hint_block = ""
    if system_hints:
        hint_block = (
            "Priority investigated systems (use these EXACT names in the system field):\n"
            + "\n".join(f"- {n}" for n in system_hints)
            + "\n\n"
        )
    user = (
        f"{hint_block}Paper text {chunk_label}:\n\n{text}\n\n"
        "Extract components, material properties, characterizations, and performance metrics "
        "for the listed systems only. JSON array only."
    )
    items: List[dict] = []
    raw = ""
    for attempt in range(1, 4):
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": GOLD_SYSTEM},
                {"role": "user", "content": user},
            ],
            temperature=0.0,
            max_tokens=max_tokens,
        )
        raw = (resp.choices[0].message.content or "").strip()
        items = _parse_json_array(raw)
        if items:
            break
        if attempt < 3:
            print(f"  [RETRY] chunk {chunk_label} attempt {attempt} empty, retrying…", flush=True)
            time.sleep(1.5)
    if raw_dump_path:
        raw_dump_path.write_text(raw, encoding="utf-8")
    if not items:
        print(f"  [WARN] LLM 返回无法解析为条目 (raw {len(raw)} chars). "
              f"已保存: {raw_dump_path}" if raw_dump_path else "")
    else:
        print(f"  parsed {len(items)} items from chunk {chunk_label or ''}")
    return _assign_item_keys(items)


def build_gold_from_pdf(
    pdf_path: Path,
    out_path: Path,
    max_chars: int,
    chunk_chars: int,
    max_tokens: int = GOLD_MAX_TOKENS,
    *,
    system_hints: Optional[List[str]] = None,
) -> List[dict]:
    client, model = _get_llm_client()
    full_text = _read_pdf_text(pdf_path, max_chars=max_chars)
    print(f"  PDF text length: {len(full_text)} chars")
    if len(full_text.strip()) < 200:
        raise RuntimeError(
            f"PDF 提取文本过短（{len(full_text)} chars），可能是扫描版 PDF，无法生成 gold。"
        )

    if system_hints:
        print(f"  System hints: {len(system_hints)} names from pred JSON")

    raw_dir = out_path.parent / "gold_llm_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    all_items: List[dict] = []
    chunks = (
        [full_text]
        if len(full_text) <= chunk_chars
        else [full_text[i : i + chunk_chars] for i in range(0, len(full_text), chunk_chars)]
    )
    for i, ch in enumerate(chunks, 1):
        label = "" if len(chunks) == 1 else f"(part {i}/{len(chunks)})"
        print(f"  LLM gold extraction {label} …", flush=True)
        dump = raw_dir / f"chunk_{i:02d}.txt"
        all_items.extend(
            _llm_extract_gold_from_text(
                ch, client, model, label,
                max_tokens=max_tokens,
                raw_dump_path=dump,
                system_hints=system_hints,
            )
        )
        if len(chunks) > 1:
            time.sleep(0.5)

    # 去重
    seen: set[str] = set()
    deduped: List[dict] = []
    for it in all_items:
        k = it.get("item_key", "")
        if k and k not in seen:
            seen.add(k)
            deduped.append(it)

    deduped = filter_items_for_eval(deduped)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for it in deduped:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    print(f"  Gold items: {len(deduped)} → {out_path}")
    if not deduped:
        raise RuntimeError(
            "Gold 抽取结果为 0 条！常见原因：\n"
            "  1) LLM 输出 JSON 被截断 → 已提高 max_tokens；请查看 gold_llm_raw/\n"
            "  2) API/模型异常 → 检查 .env 中 LLM_MODEL / LLM_BASE_URL\n"
            "  3) 勿在 gold 生成成功前单独跑 eval"
        )
    return deduped


def export_pred(json_path: Path, out_path: Path) -> List[dict]:
    data = load_extraction_json(json_path)
    items = dedupe_items(flatten_structured_output(data))
    rows = [it.to_dict() for it in items]
    items_to_jsonl(items, out_path)
    print(f"  Pred items: {len(rows)} → {out_path}")
    return rows


def run_eval(
    pred: List[dict],
    gold: List[dict],
    out_dir: Path,
    target_f1: float,
    *,
    match_mode: str = "fuzzy",
    gold_mode: str = "pdf",
) -> dict:
    pred_eval, gold_eval = prepare_eval_sets(pred, gold, bilateral=(gold_mode == "pdf"))
    by_cat = match_by_category(pred_eval, gold_eval, mode=match_mode)  # type: ignore[arg-type]
    micro, macro = micro_macro_f1(by_cat)

    per_cat = {c: m.to_dict() for c, m in by_cat.items()}
    summary = {
        "match_mode": match_mode,
        "gold_mode": gold_mode,
        "eval_scope": "bilateral" if gold_mode == "pdf" else "full",
        "excluded_categories": sorted(EXCLUDED_EVAL_CATEGORIES),
        "pred_items_evaluated": len(pred_eval),
        "gold_items_evaluated": len(gold_eval),
        "micro": micro,
        "macro": macro,
        "by_category": per_cat,
        "target_f1": target_f1,
        "passes_target": passes_threshold({"micro": micro}, target_f1),
        "pred_graph": graph_stats_from_items(pred_eval),
        "gold_graph": graph_stats_from_items(gold_eval),
    }

    m = match_items(pred_eval, gold_eval, mode=match_mode)  # type: ignore[arg-type]
    fp_items = [p for p in pred_eval if p.get("item_key") in m.fp_keys][:50]
    fn_items = [g for g in gold_eval if g.get("item_key") in m.fn_keys][:50]

    (out_dir / "eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "false_positives.json").write_text(
        json.dumps(fp_items, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "false_negatives.json").write_text(
        json.dumps(fn_items, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# Extraction Quality Report",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        f"Match mode: **{match_mode}** (`fuzzy` = 子串/同义 token + 数值容差 + Ink-A/B/C 归一)",
        f"Excluded categories: {', '.join(sorted(EXCLUDED_EVAL_CATEGORIES)) or '(none)'}",
        f"Items evaluated: pred={summary['pred_items_evaluated']}, gold={summary['gold_items_evaluated']} "
        f"(PDF 模式：双边锚定范围；pred material vol%/粒径展开为 material_property)",
        "",
        "## Micro (overall)",
        "",
        f"| Precision | Recall | F1 | Pass (>={target_f1:.0%}) |",
        f"|-----------|--------|-----|------------------------|",
        f"| {micro['precision']:.3f} | {micro['recall']:.3f} | {micro['f1']:.3f} | "
        f"{'YES' if summary['passes_target'] else 'NO'} |",
        "",
        "## By category",
        "",
        "| Category | P | R | F1 | TP | FP | FN |",
        "|----------|---|---|-----|----|----|-----|",
    ]
    for cat, s in sorted(per_cat.items()):
        lines.append(
            f"| {cat} | {s['precision']:.3f} | {s['recall']:.3f} | {s['f1']:.3f} | "
            f"{s['tp']} | {s['fp']} | {s['fn']} |"
        )
    lines.extend([
        "",
        "## Graph stats",
        "",
        "（仅 material 组分节点，不含 relation）",
        "",
        f"- Pred: nodes={summary['pred_graph']['node_count']}, edges={summary['pred_graph']['edge_count']}",
        f"- Gold: nodes={summary['gold_graph']['node_count']}, edges={summary['gold_graph']['edge_count']}",
        "",
        "## Notes",
        "",
        "- Gold 来自 PDF 独立抽取；Pred 来自 JSON。",
        f"- 匹配模式：{match_mode}（子串模糊 / exact 精确 item_key）。",
        f"- 已排除类别：{', '.join(sorted(EXCLUDED_EVAL_CATEGORIES))}。",
        "- 评估范围：Table 1 组分 + 烧结密度/相对密度（已过滤 feedhorn、合成工艺、TGA 等扩展段落）。",
        "- 匹配增强：Ink-A/B/C 归一、跨 char/property 指标对齐、vol% 展开、碳黑去重。",
        "- 未达 90% 时查看 false_positives.json / false_negatives.json。",
        "- 建议人工修正 gold_items.jsonl 后再跑 eval。",
    ])
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def main() -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = RUN_OUTPUT_DIR or (EVAL_ROOT / "results" / f"extraction_eval_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_path = RUN_PRED_PATH or (out_dir / "pred_items.jsonl")
    gold_path = RUN_GOLD_PATH or (out_dir / "gold_items.jsonl")

    print("=== Extraction Quality Eval ===")
    print(f"  mode   : {RUN_MODE}")
    print(f"  json   : {RUN_JSON}")
    print(f"  pdf    : {RUN_PDF}")
    print(f"  out    : {out_dir}")
    print(f"  target : F1 >= {TARGET_F1:.0%}")
    print(f"  match  : {RUN_MATCH_MODE}")
    print(f"  env    : {ROOT / '.env'}")
    print(f"  llm    : {LLM_MODEL or '(default)'} @ {LLM_BASE_URL or '(openai default)'}")
    print()

    pred: List[dict] = []
    gold: List[dict] = []

    if RUN_MODE in ("export_pred", "all"):
        if not RUN_JSON.is_file():
            print(f"[ERROR] JSON not found: {RUN_JSON}")
            return 1
        pred = export_pred(RUN_JSON, pred_path)

    if RUN_MODE in ("gold", "all"):
        if not RUN_PDF.is_file():
            print(f"[ERROR] PDF not found: {RUN_PDF}")
            return 1
        gold = build_gold_from_pdf(
            RUN_PDF, gold_path, PDF_MAX_CHARS, GOLD_CHUNK_CHARS, GOLD_MAX_TOKENS,
        )

    if RUN_MODE == "eval":
        if not pred_path.is_file() or not gold_path.is_file():
            print(f"[ERROR] 需要 pred_items.jsonl 和 gold_items.jsonl")
            print(f"  pred: {pred_path} exists={pred_path.is_file()}")
            print(f"  gold: {gold_path} exists={gold_path.is_file()}")
            return 1
        pred = [x.to_dict() for x in items_from_jsonl(pred_path)] if not pred else pred
        gold = [x for x in (json.loads(l) for l in gold_path.read_text(encoding="utf-8").splitlines() if l.strip())]

    if RUN_MODE in ("eval", "all"):
        if not pred:
            pred = [x.to_dict() for x in items_from_jsonl(pred_path)]
        if not gold:
            if not gold_path.is_file() or gold_path.stat().st_size == 0:
                print("[ERROR] gold_items.jsonl 为空或不存在，无法评估。")
                print("  请先 RUN_MODE='gold' 或 'all' 成功生成 gold，或设置 RUN_GOLD_PATH。")
                print(f"  期望路径: {gold_path}")
                return 1
            gold = [json.loads(l) for l in gold_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not gold:
            print("[ERROR] Gold 条目数为 0，评估无意义（会出现 FP=全部、F1=0）。")
            return 1
        print(
            f"  Eval: pred={len(pred)} gold={len(gold)} "
            f"(prepared {len(prepare_items_for_eval(pred, is_gold=False))}/"
            f"{len(prepare_items_for_eval(gold, is_gold=True, pred_ref=pred))}, "
            f"excl={','.join(sorted(EXCLUDED_EVAL_CATEGORIES))}) match={RUN_MATCH_MODE}"
        )
        summary = run_eval(pred, gold, out_dir, TARGET_F1, match_mode=RUN_MATCH_MODE)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f"\nReport: {out_dir / 'report.md'}")
        if not summary["passes_target"]:
            print(f"\n[WARN] Micro F1={summary['micro']['f1']:.3f} < target {TARGET_F1:.0%}")
            print("  → 检查 false_positives / false_negatives，或人工修订 gold_items.jsonl")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
