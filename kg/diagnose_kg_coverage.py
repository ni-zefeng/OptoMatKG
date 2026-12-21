#!/usr/bin/env python
"""
统计知识图谱中与光电探测器 / 1550 nm / 探测率等相关的条目规模（用于解释「全库导入仍无法满足全部指标」）。

用法（项目根目录）:
  python kg/diagnose_kg_coverage.py
"""

from __future__ import annotations

import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from dotenv import load_dotenv

load_dotenv()

from tools.neo4j_kg import _get_graph

QUERIES = {
    "System 总数": "MATCH (sy:System) RETURN count(sy) AS n",
    "Performance 节点数": "MATCH (p:Performance) RETURN count(p) AS n",
    "至少 1 条 Performance 的 System": """
        MATCH (sy:System)-[:HAS_PERFORMANCE]->(:Performance)
        RETURN count(DISTINCT sy) AS n
    """,
    "perfName/perfValue 含 detectivity 或 D*": """
        MATCH (sy:System)-[:HAS_PERFORMANCE]->(p:Performance)
        WHERE toLower(coalesce(p.perfName,'') + ' ' + coalesce(p.perfValue,'')) CONTAINS 'detect'
           OR coalesce(p.perfValue,'') CONTAINS 'D*'
           OR toLower(coalesce(p.perfName,'')) CONTAINS 'jones'
        RETURN count(DISTINCT sy) AS n
    """,
    "perf 含 1550 或 1.55": """
        MATCH (sy:System)-[:HAS_PERFORMANCE]->(p:Performance)
        WHERE coalesce(p.perfValue,'') CONTAINS '1550'
           OR coalesce(p.perfValue,'') CONTAINS '1.55'
           OR toLower(coalesce(p.useCondition,'')) CONTAINS '1550'
        RETURN count(DISTINCT sy) AS n
    """,
    "同时含 detectivity 类 + 1550 的 System": """
        MATCH (sy:System)-[:HAS_PERFORMANCE]->(p:Performance)
        WITH sy,
             any(x IN collect(p) WHERE
                 toLower(coalesce(x.perfName,'') + ' ' + coalesce(x.perfValue,'')) CONTAINS 'detect'
                 OR coalesce(x.perfValue,'') CONTAINS 'D*') AS has_d,
             any(x IN collect(p) WHERE
                 coalesce(x.perfValue,'') CONTAINS '1550'
                 OR coalesce(x.perfValue,'') CONTAINS '1.55'
                 OR toLower(coalesce(x.useCondition,'')) CONTAINS '1550') AS has_wl
        WHERE has_d AND has_wl
        RETURN count(sy) AS n
    """,
    "含 dark current 的 System": """
        MATCH (sy:System)-[:HAS_PERFORMANCE]->(p:Performance)
        WHERE toLower(coalesce(p.perfName,'')) CONTAINS 'dark'
           OR toLower(coalesce(p.perfValue,'')) CONTAINS 'dark'
        RETURN count(DISTINCT sy) AS n
    """,
    "含 response time 的 System": """
        MATCH (sy:System)-[:HAS_PERFORMANCE]->(p:Performance)
        WHERE toLower(coalesce(p.perfName,'')) CONTAINS 'response'
           OR toLower(coalesce(p.perfValue,'')) CONTAINS 'response'
        RETURN count(DISTINCT sy) AS n
    """,
}


def main() -> int:
    g = _get_graph()
    print("=== Neo4j 图谱覆盖诊断（光电相关）===\n")
    for title, cypher in QUERIES.items():
        row = g.run(cypher).data()
        n = row[0]["n"] if row else 0
        print(f"{title}: {n:,}")
    print(
        "\n说明：若「同时含 detectivity + 1550」远小于 System 总数，"
        "则即使用全库索引，也很难在 KG 里找到同时满足 D*、1550 nm、"
        "暗电流、响应时间的完整证据；回答会退化为「最接近条目 + 领域建议」。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
