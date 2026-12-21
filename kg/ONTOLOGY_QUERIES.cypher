// =============================================================================
// 本体图定稿所需数据 — 在 Neo4j Browser（test0915$）中依次执行，把结果表复制给助手
// =============================================================================

// 【必做 1】每种关系的 起点标签 → 终点标签 + 数量（定稿边的依据）
MATCH (a)-[r]->(b)
WITH labels(a)[0] AS from_label, type(r) AS rel, labels(b)[0] AS to_label, count(*) AS c
RETURN from_label, rel, to_label, c
ORDER BY c DESC;

// 【必做 2】HAS_PROPERTY 方向（Property 挂在谁下面）
MATCH (a)-[:HAS_PROPERTY]->(b)
RETURN labels(a)[0] AS from_label, labels(b)[0] AS to_label, count(*) AS c;

// 【必做 3】各节点标签数量（论文 Table 用）
MATCH (n)
RETURN labels(n)[0] AS label, count(*) AS cnt
ORDER BY cnt DESC;

// 【选做 4】Document 与 Study 如何关联
MATCH (d:Document)-[r]-(x)
RETURN type(r) AS rel, labels(x)[0] AS neighbor, count(*) AS c
ORDER BY c DESC
LIMIT 15;

MATCH (st:Study)-[r]-(x)
RETURN type(r) AS rel, labels(x)[0] AS neighbor, count(*) AS c
ORDER BY c DESC
LIMIT 15;

// 【选做 5】CONSIST_OF 与 HAS_MATERIAL 是否重复
MATCH (a)-[:CONSIST_OF]->(b) RETURN labels(a)[0] AS f, labels(b)[0] AS t, count(*) AS c;
MATCH (a)-[:HAS_MATERIAL]->(b) RETURN labels(a)[0] AS f, labels(b)[0] AS t, count(*) AS c;
