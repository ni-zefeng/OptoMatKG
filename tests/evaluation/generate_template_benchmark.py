#!/usr/bin/env python
"""
从 kg/embeddings/system_index/meta.jsonl 自动生成 template 评测集。

每条样本：从 System 卡片反写 query，gold_doi / gold_sys_id 即来源行（无需人工猜答案）。

用法（项目根目录）:
  python tests/evaluation/generate_template_benchmark.py --count 30
  python tests/evaluation/generate_template_benchmark.py --count 50 --seed 42 --out tests/evaluation/eval_inverse_design_template.jsonl
  python tests/evaluation/generate_template_benchmark.py --index-dir kg/embeddings/system_index --dedup-doi

生成后跑 baseline:
  python tests/evaluation/run_baseline_comparison.py --dataset tests/evaluation/eval_inverse_design_template.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Iterator, Optional

_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INDEX_DIR = _ROOT / "kg" / "embeddings" / "system_index"
DEFAULT_OUT = Path(__file__).resolve().parent / "eval_inverse_design_template.jsonl"

_GENERIC_NAME_RE = re.compile(
    r"^(materials?\s+and\s+thin\s+films?|nanostructures?\s+and\s+heterostructures?)$",
    re.I,
)


def parse_card_text(text: str) -> dict:
    """解析 system_card_text 拼接串。"""
    parts = [p.strip() for p in (text or "").split(" | ") if p.strip()]
    out = {
        "study_token": "",
        "original_name": "",
        "sys_name": "",
        "materials": [],
        "processes": [],
        "performances": [],
    }
    if not parts:
        return out

    idx = 0
    if parts[0].lower().startswith("study "):
        out["study_token"] = parts[0][6:].strip()
        idx = 1

    if idx < len(parts) and not parts[idx].startswith(
        ("materials:", "processes:", "performance:")
    ):
        out["original_name"] = parts[idx]
        idx += 1
    if idx < len(parts) and not parts[idx].startswith(
        ("materials:", "processes:", "performance:")
    ):
        out["sys_name"] = parts[idx]
        idx += 1

    for p in parts[idx:]:
        lower = p.lower()
        if lower.startswith("materials:"):
            raw = p.split(":", 1)[1]
            out["materials"] = [m.strip() for m in raw.split(",") if m.strip()]
        elif lower.startswith("processes:"):
            raw = p.split(":", 1)[1]
            out["processes"] = [x.strip() for x in raw.split(",") if x.strip()]
        elif lower.startswith("performance:"):
            raw = p.split(":", 1)[1]
            out["performances"] = [x.strip() for x in raw.split(",") if x.strip()]

    return out


def _short_list(items: list[str], n: int) -> list[str]:
    return [x for x in items if x][:n]


def _normalize_metric(name: str) -> str:
    s = (name or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s[:80]


def build_query(parsed: dict) -> Optional[str]:
    """由卡片字段反写英文 query；信息不足则返回 None。"""
    title = (parsed.get("original_name") or parsed.get("sys_name") or "").strip()
    if not title or _GENERIC_NAME_RE.match(title):
        return None

    mats = _short_list(parsed.get("materials") or [], 3)
    procs = _short_list(parsed.get("processes") or [], 2)
    perfs = _short_list(parsed.get("performances") or [], 3)

    if not mats and not perfs:
        return None

    chunks: list[str] = [f"Design or analyze the material system: {title}."]
    if mats:
        chunks.append(f"Constituent materials include {', '.join(mats)}.")
    if procs:
        chunks.append(f"Fabrication/process steps involve {', '.join(procs)}.")
    if perfs:
        chunks.append(f"Reported performance metrics include {', '.join(perfs)}.")
    return " ".join(chunks)


def iter_meta_rows(index_dir: Path) -> Iterator[dict]:
    meta_path = index_dir / "meta.jsonl"
    if not meta_path.is_file():
        raise FileNotFoundError(f"meta.jsonl not found: {meta_path}")
    with open(meta_path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at line {line_no}: {e}") from e
            doi = str(row.get("doi") or "").strip()
            sys_id = str(row.get("sys_id") or "").strip()
            text = str(row.get("text") or "").strip()
            if not doi or not sys_id or not text:
                continue
            parsed = parse_card_text(text)
            query = build_query(parsed)
            if not query:
                continue
            perfs = parsed.get("performances") or []
            yield {
                "doi": doi,
                "sys_id": sys_id,
                "text": text,
                "parsed": parsed,
                "query": query,
                "target_metrics": [_normalize_metric(p) for p in perfs[:4] if p],
            }


def filter_pool(
    pool: list[dict],
    *,
    keyword: str = "",
    require_performance: bool = True,
    min_materials: int = 1,
    dedup_doi: bool = False,
) -> list[dict]:
    kw = keyword.strip().lower()
    out: list[dict] = []
    seen_doi: set[str] = set()

    for row in pool:
        if require_performance and not row["target_metrics"]:
            continue
        if len(row["parsed"].get("materials") or []) < min_materials:
            continue
        if kw:
            blob = (row["text"] + " " + row["query"]).lower()
            if kw not in blob:
                continue
        if dedup_doi:
            if row["doi"] in seen_doi:
                continue
            seen_doi.add(row["doi"])
        out.append(row)
    return out


def sample_rows(pool: list[dict], count: int, seed: int) -> list[dict]:
    if count <= 0 or count >= len(pool):
        return list(pool)
    rng = random.Random(seed)
    return rng.sample(pool, count)


def to_eval_items(rows: list[dict], id_prefix: str = "T") -> list[dict]:
    items: list[dict] = []
    for i, row in enumerate(rows, 1):
        items.append(
            {
                "id": f"{id_prefix}{i:03d}",
                "query": row["query"],
                "gold_doi": [row["doi"]],
                "gold_sys_id": [row["sys_id"]],
                "target_metrics": row["target_metrics"],
                "subset": "template",
                "_source_text": row["text"],
            }
        )
    return items


def write_jsonl(path: Path, items: list[dict], *, include_source: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            row = dict(item)
            if not include_source:
                row.pop("_source_text", None)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    p = argparse.ArgumentParser(description="从 meta.jsonl 生成 template 评测集")
    p.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--count", type=int, default=30, help="采样条数，0=全部可用池")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--keyword", type=str, default="", help="只保留 text/query 含该关键词的样本")
    p.add_argument(
        "--require-performance",
        action="store_true",
        default=True,
        help="至少 1 条 performance（默认开启）",
    )
    p.add_argument(
        "--no-require-performance",
        action="store_false",
        dest="require_performance",
    )
    p.add_argument("--min-materials", type=int, default=1)
    p.add_argument(
        "--dedup-doi",
        action="store_true",
        help="每个 DOI 最多保留 1 题（过滤后顺序保留首条，非随机）",
    )
    p.add_argument(
        "--include-source",
        action="store_true",
        help="输出中保留 _source_text 字段便于核对",
    )
    p.add_argument(
        "--preview",
        type=int,
        default=0,
        help="只打印前 N 条预览，不写文件",
    )
    args = p.parse_args()

    print(f"Reading index: {args.index_dir / 'meta.jsonl'}")
    pool = list(iter_meta_rows(args.index_dir))
    print(f"Parsed valid template candidates: {len(pool)}")

    filtered = filter_pool(
        pool,
        keyword=args.keyword,
        require_performance=args.require_performance,
        min_materials=args.min_materials,
        dedup_doi=args.dedup_doi,
    )
    print(f"After filters: {len(filtered)}")

    if not filtered:
        print("No rows passed filters. Try --no-require-performance or clear --keyword")
        return 1

    count = args.count if args.count > 0 else len(filtered)
    selected = sample_rows(filtered, count, args.seed)
    items = to_eval_items(selected)

    if args.preview > 0:
        for item in items[: args.preview]:
            print("\n" + "-" * 60)
            try:
                print(json.dumps(item, ensure_ascii=False, indent=2))
            except UnicodeEncodeError:
                print(json.dumps(item, ensure_ascii=True, indent=2))
        print(f"\n(preview only, {min(args.preview, len(items))} shown)")
        return 0

    write_jsonl(args.out, items, include_source=args.include_source)
    print(f"Wrote {len(items)} items -> {args.out}")
    print("Run baseline:")
    print(f"  python tests/evaluation/run_baseline_comparison.py --dataset {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
