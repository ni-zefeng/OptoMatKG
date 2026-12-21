#!/usr/bin/env python
"""
DeepSeek 材料 domain 标注（单文件，无额外依赖模块）

用法:
  python label_material_domains.py
  python label_material_domains.py --csv material.csv --limit 200
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from typing import Dict, List, Optional, Tuple

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv()

DEFAULT_CSV = r"/root/autodl-tmp/material.csv"
DEFAULT_OUTPUT = r"/root/autodl-tmp/material_domains_deepseek.csv"

# ===== 材料功能域分类（7 类，内联）=====
DOMAIN_ENERGY = "Energy Storage & Conversion"
DOMAIN_ELECTRONICS = "Electronics, Optoelectronics & Thermoelectrics"
DOMAIN_MAGNETIC = "Magnetic, Multiferroic & Spintronic"
DOMAIN_SUPERCONDUCTOR = "Superconductors & Strongly Correlated"
DOMAIN_CATALYSIS = "Catalysis & Electrocatalysis"
DOMAIN_STRUCTURAL = "Structural, High-Temperature & Hard Materials"
DOMAIN_REAGENTS = "Reagents & Other"

DOMAIN_OPTIONS = [
    DOMAIN_ENERGY, DOMAIN_ELECTRONICS, DOMAIN_MAGNETIC, DOMAIN_SUPERCONDUCTOR,
    DOMAIN_CATALYSIS, DOMAIN_STRUCTURAL, DOMAIN_REAGENTS,
]

DOMAIN_DESCRIPTIONS = {
    DOMAIN_ENERGY: "电池、超级电容器、固态电解质、储氢、燃料电池等",
    DOMAIN_ELECTRONICS: "半导体、光伏、透明导电、发光、热电、二维电子材料等",
    DOMAIN_MAGNETIC: "永磁、软磁、多铁、磁光、自旋电子学",
    DOMAIN_SUPERCONDUCTOR: "传统超导、铜基/镍基超导、重费米子、莫特绝缘体等",
    DOMAIN_CATALYSIS: "多相催化、电催化、光催化",
    DOMAIN_STRUCTURAL: "合金、金属间化合物、硼化物、碳化物、氮化物、硅化物、陶瓷涂层等",
    DOMAIN_REAGENTS: "前驱体、溶剂、反应气、未成型或罕见应用场景的化合物",
}

_DOMAIN_ALIASES = {
    "electronics & thermoelectrics": DOMAIN_ELECTRONICS,
    "multiferroic & spintronic": DOMAIN_MAGNETIC,
    "temperature & hard materials": DOMAIN_STRUCTURAL,
    "energy storage & conversion": DOMAIN_ENERGY,
    "superconductors & strongly correlated": DOMAIN_SUPERCONDUCTOR,
    "catalysis & electrocatalysis": DOMAIN_CATALYSIS,
    "reagents & other": DOMAIN_REAGENTS,
    "other": DOMAIN_REAGENTS,
}


def normalize_domain(raw: str) -> str:
    domain = str(raw).strip().strip('"').strip("'")
    if not domain or domain.lower() in {"nan", "none", ""}:
        return DOMAIN_REAGENTS
    if domain in DOMAIN_OPTIONS:
        return domain
    lower = domain.lower()
    if lower in _DOMAIN_ALIASES:
        return _DOMAIN_ALIASES[lower]
    for opt in DOMAIN_OPTIONS:
        if opt.lower() == lower or opt.lower() in lower or lower in opt.lower():
            return opt
    for alias, mapped in _DOMAIN_ALIASES.items():
        if alias in lower or lower in alias:
            return mapped
    if "electronic" in lower or "semiconductor" in lower or "thermoelectric" in lower:
        return DOMAIN_ELECTRONICS
    if "magnetic" in lower or "multiferroic" in lower:
        return DOMAIN_MAGNETIC
    if "superconduct" in lower:
        return DOMAIN_SUPERCONDUCTOR
    if "catalys" in lower:
        return DOMAIN_CATALYSIS
    if "structural" in lower or "hard material" in lower:
        return DOMAIN_STRUCTURAL
    if "energy" in lower or "battery" in lower:
        return DOMAIN_ENERGY
    return DOMAIN_REAGENTS


def build_system_prompt() -> str:
    lines = [
        "You are a materials science expert. Classify each chemical formula into exactly ONE functional domain.",
        "Choose the PRIMARY and most common application/function in the materials literature.",
        "",
        "Allowed categories (reply with one of these exact English strings):",
    ]
    for domain in DOMAIN_OPTIONS:
        lines.append(f"- {domain}  ({DOMAIN_DESCRIPTIONS[domain]})")
    lines.extend([
        "",
        "Reply ONLY with valid JSON, no markdown:",
        '{"domain": "<category>", "reason": "<one short sentence in English>"}',
    ])
    return "\n".join(lines)


SYSTEM_PROMPT = build_system_prompt()


def get_client() -> OpenAI:
    api_key = (
        os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("LLM_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    )
    base_url = os.environ.get("LLM_BASE_URL") or "https://api.deepseek.com"
    if not api_key:
        raise RuntimeError("请设置 DEEPSEEK_API_KEY 或 LLM_API_KEY 环境变量")
    return OpenAI(api_key=api_key, base_url=base_url)


def get_model_name() -> str:
    return os.environ.get("LLM_MODEL", "deepseek-v4-pro").strip().strip('"')


def is_single_element(formula: str) -> bool:
    formula = str(formula).strip()
    if not formula:
        return True
    try:
        from pymatgen.core import Composition
        return len(Composition(formula).elements) == 1
    except Exception:
        pass
    cleaned = re.sub(r"[\s\-_]", "", formula)
    return bool(re.fullmatch(r"[A-Z][a-z]?", cleaned))


def load_materials(csv_path: str, material_col: Optional[str] = None) -> List[str]:
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"CSV 为空: {csv_path}")
    col = material_col
    if col is None:
        for c in ("mp_id", "formula", "material", "name"):
            if c in df.columns:
                col = c
                break
        if col is None:
            col = df.columns[0]
    materials = df[col].astype(str).str.strip().replace({"nan": "", "None": ""}).tolist()
    materials = [m for m in materials if m]
    seen, unique = set(), []
    for m in materials:
        if m.lower() not in seen:
            seen.add(m.lower())
            unique.append(m)
    return unique


def select_materials(materials: List[str], limit: int, seed: int) -> Tuple[List[str], int]:
    filtered = [m for m in materials if not is_single_element(m)]
    import random
    rng = random.Random(seed)
    pool = filtered.copy()
    rng.shuffle(pool)
    return pool[:limit], len(materials) - len(filtered)


def parse_llm_json(text: str) -> Dict[str, str]:
    text = text.strip()
    if "```" in text:
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if m:
            text = m.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        text = text[start : end + 1]
    data = json.loads(text)
    return {
        "domain": normalize_domain(str(data.get("domain", ""))),
        "reason": str(data.get("reason", "")).strip(),
    }


def classify_material(
    client: OpenAI, model: str, material: str,
    *, use_thinking: bool = True, max_retries: int = 3,
) -> Dict[str, str]:
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            kwargs = {
                "model": model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Chemical formula: {material}"},
                ],
                "stream": False,
                "temperature": 0,
            }
            if use_thinking:
                kwargs["reasoning_effort"] = "high"
                kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
            content = client.chat.completions.create(**kwargs).choices[0].message.content or ""
            return parse_llm_json(content)
        except Exception as e:
            last_err = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"分类失败 [{material}]: {last_err}")


def load_existing(output_path: str) -> Dict[str, Dict[str, str]]:
    if not os.path.exists(output_path):
        return {}
    done = {}
    for _, row in pd.read_csv(output_path).iterrows():
        mat = str(row.get("material", "")).strip()
        if mat:
            done[mat.lower()] = {
                "material": mat,
                "domain": str(row.get("domain", "")),
                "reason": str(row.get("reason", "")),
            }
    return done


def save_results(rows: List[Dict[str, str]], output_path: str) -> None:
    pd.DataFrame(rows, columns=["material", "domain", "reason"]).to_csv(
        output_path, index=False, encoding="utf-8-sig"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="DeepSeek 材料 domain 标注")
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--material-col", default=None)
    parser.add_argument("--sleep", type=float, default=0.5)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        print(f"✗ 找不到 CSV: {args.csv}")
        return 1

    print("=" * 60)
    print("DeepSeek 材料 Domain 标注")
    print("=" * 60)

    all_materials = load_materials(args.csv, args.material_col)
    selected, skipped_single = select_materials(all_materials, args.limit, args.seed)
    existing = load_existing(args.output)
    todo = [m for m in selected if m.lower() not in existing]

    print(f"\n  总材料: {len(all_materials)} | 跳过单元素: {skipped_single} | 待标注: {len(selected)}")
    print(f"  已完成: {len(selected) - len(todo)} | 本次请求: {len(todo)}")
    print(f"  输出: {args.output}")

    if not todo:
        print("\n✓ 全部已完成")
        return 0

    client = get_client()
    model = args.model or get_model_name()
    results = [existing[m.lower()] for m in selected if m.lower() in existing]
    failed = []

    for material in tqdm(todo, desc="标注进度"):
        try:
            out = classify_material(client, model, material, use_thinking=not args.no_thinking)
            row = {"material": material, "domain": out["domain"], "reason": out["reason"]}
            results.append(row)
            existing[material.lower()] = row
            save_results(results, args.output)
            tqdm.write(f"  ✓ {material} → {out['domain']}")
        except Exception as e:
            failed.append(material)
            tqdm.write(f"  ✗ {material}: {e}")
        if args.sleep > 0:
            time.sleep(args.sleep)

    print(f"\n✓ 完成 {len(results)}/{len(selected)}，已保存: {args.output}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
