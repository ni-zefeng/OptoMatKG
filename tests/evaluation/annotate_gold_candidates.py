#!/usr/bin/env python
"""
根据用户问题，从向量索引 / Neo4j 列出 gold 标注候选，方便填写 eval_inverse_design.jsonl。

用法（项目根目录）:
  python tests/evaluation/annotate_gold_candidates.py "ZnO UV photodetector dark current"
  python tests/evaluation/annotate_gold_candidates.py --from-file tests/evaluation/eval_inverse_design.jsonl --id Q04

输出：Top 候选 (doi, sys_id, 体系名, 语义分数)，复制到 jsonl 的 gold_doi / gold_sys_id。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv

load_dotenv(_ROOT / ".env")


def _semantic_candidates(query: str, topk: int = 15) -> list[dict]:
    from kg.matreason_embedding import index_available, semantic_search_systems

    if not index_available():
        return []
    hits = semantic_search_systems(query, topk=topk)
    return [
        {
            "doi": h.doi,
            "sys_id": h.sys_id,
            "score": round(h.score, 4),
            "source": "semantic",
            "preview": (h.text or "")[:160],
        }
        for h in hits
    ]


def _neo4j_candidates(query: str, topk: int = 10) -> list[dict]:
    try:
        from tools.neo4j_kg import _get_graph
    except Exception as e:
        print(f"[Neo4j 不可用] {e}")
        return []

    # 取 query 里较长的英文/数字 token 做模糊匹配
    tokens = [t for t in query.replace(",", " ").split() if len(t) >= 3][:6]
    if not tokens:
        return []

    g = _get_graph()
    cypher = """
    MATCH (st:Study)-[:HAS_SYSTEM]->(sy:System)
    WHERE any(t IN $tokens WHERE
        toLower(coalesce(sy.originalName,'') + ' ' + coalesce(sy.sysName,'')) CONTAINS toLower(t))
    OPTIONAL MATCH (sy)-[:CONSIST_OF]->(m:Material)
    OPTIONAL MATCH (sy)-[:HAS_PERFORMANCE]->(pf:Performance)
    WITH st, sy,
         collect(DISTINCT m.matName)[0..5] AS materials,
         collect(DISTINCT pf.perfName)[0..5] AS performances
    RETURN st.studyId AS doi,
           sy.sysId AS sys_id,
           coalesce(sy.originalName, sy.sysName) AS system_name,
           materials,
           performances
    LIMIT $limit
    """
    rows = list(g.run(cypher, parameters={"tokens": tokens, "limit": topk}))
    out: list[dict] = []
    for r in rows:
        out.append(
            {
                "doi": r.get("doi"),
                "sys_id": r.get("sys_id"),
                "score": None,
                "source": "neo4j_keyword",
                "system_name": r.get("system_name"),
                "materials": r.get("materials") or [],
                "performances": r.get("performances") or [],
            }
        )
    return out


def _merge_unique(cands: list[dict]) -> list[dict]:
    seen: set[tuple[str, str]] = set()
    merged: list[dict] = []
    for c in cands:
        key = (str(c.get("doi") or ""), str(c.get("sys_id") or ""))
        if not key[0] or key in seen:
            continue
        seen.add(key)
        merged.append(c)
    return merged


def _print_candidates(query: str, items: list[dict]) -> None:
    print("\n" + "=" * 72)
    print("Query:", query)
    print("=" * 72)
    if not items:
        print("无候选。请检查：向量索引是否已 build、Neo4j 是否可连。")
        return
    for i, c in enumerate(items, 1):
        print(f"\n[{i}] source={c.get('source')}  score={c.get('score')}")
        print(f"    gold_doi     : {c.get('doi')}")
        print(f"    gold_sys_id  : {c.get('sys_id')}")
        if c.get("system_name"):
            print(f"    system_name  : {c.get('system_name')}")
        if c.get("materials"):
            print(f"    materials    : {', '.join(c['materials'][:5])}")
        if c.get("performances"):
            print(f"    performances : {', '.join(c['performances'][:5])}")
        if c.get("preview"):
            print(f"    card_preview : {c.get('preview')}")
    print("\n--- 复制到 eval_inverse_design.jsonl 示例 ---")
    if items:
        c = items[0]
        example = {
            "id": "Qxx",
            "query": query,
            "gold_doi": [c.get("doi")],
            "gold_sys_id": [c.get("sys_id")],
            "target_metrics": ["..."],
            "subset": "template",
        }
        print(json.dumps(example, ensure_ascii=False))


def load_query_from_jsonl(path: Path, qid: str) -> str:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if str(row.get("id")) == qid:
                return str(row["query"])
    raise SystemExit(f"未找到 id={qid} in {path}")


def main() -> int:
    p = argparse.ArgumentParser(description="列出 gold 标注候选 (doi, sys_id)")
    p.add_argument("query", nargs="?", default="", help="用户问题文本")
    p.add_argument("--from-file", type=Path, help="从 jsonl 读取 query")
    p.add_argument("--id", type=str, help="配合 --from-file 指定题目 id")
    p.add_argument("--topk", type=int, default=15)
    args = p.parse_args()

    if args.from_file and args.id:
        query = load_query_from_jsonl(args.from_file, args.id)
    elif args.query:
        query = args.query
    else:
        p.error("请提供 query 文本，或 --from-file + --id")

    semantic = _semantic_candidates(query, topk=args.topk)
    neo4j = _neo4j_candidates(query, topk=args.topk)
    merged = _merge_unique(semantic + neo4j)
    _print_candidates(query, merged)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
