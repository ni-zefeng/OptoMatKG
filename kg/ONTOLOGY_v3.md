# OptoMatKG Schema v3（定稿）

## 实体（9 类）

| 标签 | 含义 |
|------|------|
| Study | 文献（DOI） |
| Process | 工艺步骤 |
| System | 研究体系/器件样品 |
| Material | 材料组分 |
| Structure | 微纳结构/形貌 |
| Property | 材料本征属性 |
| Performance | 体系/器件性能 |
| Measurement | 测录条目 |
| Characterization | 表征手段/技术（XPS、XRD 等） |

**不再使用** Device、Document 作为论文本体节点。

## 关系（11 种）

| from | rel | to |
|------|-----|-----|
| Study | HAS_PROCESS | Process |
| Study | HAS_SYSTEM | System |
| Process | ACT_ON | System |
| System | CONSIST_OF | Material |
| Material | HAS_STRUCTURE | Structure |
| Material | HAS_PROPERTY | Property |
| Structure | DETERMINES | Property |
| System | HAS_PERFORMANCE | Performance |
| Property | TESTED_BY | Measurement |
| Performance | TESTED_BY | Measurement |
| Measurement | OBTAINED_WITH | Characterization |

## 导入规则（`import_kg_to_neo4j.py`）

- `ACT_ON`：仅当一篇文献只有一个 `investigated_system` 时，将该 Study 下全部 Process 连到该 System。
- `Characterization`：仅由 `measurement_method` 规范化生成，表示**技术手段**。
- 原 `system_characterization`：形态/结构类 → `Structure`；其余 → 主材料下 `Property`。
- `Structure -DETERMINES-> Property`：同材料共现推断边（非严格因果）；按名称语义匹配，每结构最多 3 条。
- `Material.matId`：默认 `study_system` 模式（`{sysId}|{name}|{mp_id}`），同文献多体系不共享材料节点；设 `KG_MATERIAL_ID_MODE=global` 可恢复旧全局 ID。
- `system_characterization` 归属材料：单材料直挂；多材料时按名称/化学式在文本中匹配，否则挂首个材料。
- 事务：每 JSON 文件内按 System 分批 commit，降低大文献 OOM 风险。

## 重导步骤

```bash
# 1. 全量清空并重导（默认 WIPE_DATABASE_BEFORE_IMPORT=True）
python kg/import_kg_to_neo4j.py --dataset "你的dataset路径"

# 2. 重建语义索引（schema 变更后必须）
python kg/build_system_embeddings.py

# 3. 生成本体图
python kg/generate_ontology_diagram.py --variant v2
```

## 检索 API 字段（`tools/neo4j_kg.py`）

返回字段含：`materials`, `processes`, `act_on_processes`, `performances`, `structures`, `characterization_techniques`, `material_properties`。

为兼容旧 UI，自动将 `characterization_techniques` 映射为 `characterizations: [{name: ...}]`。
