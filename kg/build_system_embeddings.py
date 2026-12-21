#!/usr/bin/env python
"""
从 Neo4j 批量导出 System 文本卡片，用 MatReason 语义嵌入编码并写入向量索引。

==========================================================================
PyCharm 运行配置（推荐）
==========================================================================
1. Script path:
     kg/build_system_embeddings.py
2. Working directory（必须）:
     项目根目录 MatSci-LLM-Agents
3. Python interpreter:
     必须已安装 torch / transformers / py2neo / numpy
     （若报 No module named 'torch'，说明选错了解释器）
4. Parameters（任选其一）:
     （留空）              → 全库重建
     --limit 1000         → 先试跑 1000 条
     --batch-size 16      → GPU 显存不够时减小
5. 也可只改下方 ``PYCHARM_CONFIG``，无需填 Parameters。

环境变量（可选）:
  NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD
  MATREASON_BERT_PATH 或 MATSCI_BERT_PATH
  MATREASON_INDEX_DIR 或 MATSCI_INDEX_DIR

输出目录默认: kg/embeddings/system_index/
  - embeddings.npy
  - meta.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.chdir(_ROOT)

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# PyCharm：改这里即可（命令行参数会覆盖同名字段）
# ---------------------------------------------------------------------------
PYCHARM_CONFIG = {
    # 0 = 全库；试跑可改成 1000 / 5000
    "limit": 0,
    # Neo4j 每页读取条数
    "page_size": 500,
    # 编码 batch；CPU 可用 8–16，GPU 可用 32–64
    "batch_size": 32,
    # 空字符串 = 使用默认 kg/embeddings/system_index
    "index_dir": "",
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# 键集分页：避免大 SKIP 变慢
CYPHER_PAGE = """
MATCH (st:Study)-[:HAS_SYSTEM]->(sy:System)
WHERE ($last_doi = '' OR st.studyId > $last_doi
       OR (st.studyId = $last_doi AND sy.sysId > $last_sys))
WITH st, sy
ORDER BY st.studyId, sy.sysId
LIMIT $limit
OPTIONAL MATCH (sy)-[:CONSIST_OF]->(m:Material)
OPTIONAL MATCH (m)-[:HAS_STRUCTURE]->(stn:Structure)
OPTIONAL MATCH (st)-[:HAS_PROCESS]->(pr:Process)
OPTIONAL MATCH (sy)-[:HAS_PERFORMANCE]->(pf:Performance)
WITH st, sy,
     collect(DISTINCT m.matName)[0..8] AS materials,
     collect(DISTINCT trim(
         coalesce(stn.structName, '') + ': ' +
         coalesce(toString(stn.structValue), '') + ' ' +
         coalesce(stn.descText, '')
     ))[0..6] AS structures,
     collect(DISTINCT pr.procName)[0..6] AS processes,
     collect(DISTINCT trim(
         coalesce(pf.perfName, '') + ': ' +
         coalesce(toString(pf.perfValue), '') + ' ' +
         coalesce(pf.unit, '') + ' ' +
         coalesce(pf.useCondition, '')
     ))[0..12] AS performances
RETURN st.studyId AS doi,
       sy.sysId AS sys_id,
       coalesce(sy.originalName, '') AS original_name,
       coalesce(sy.sysName, '') AS sys_name,
       materials AS materials,
       structures AS structures,
       processes AS processes,
       performances AS performances
"""

CYPHER_COUNT = """
MATCH (:Study)-[:HAS_SYSTEM]->(:System)
RETURN count(*) AS c
"""


def _check_deps() -> None:
    missing: list[str] = []
    for mod in ("torch", "transformers", "numpy", "py2neo"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        exe = sys.executable
        raise SystemExit(
            "缺少依赖: "
            + ", ".join(missing)
            + f"\n当前解释器: {exe}"
            + "\n请在 PyCharm → Settings → Project → Python Interpreter 中选择已装 torch 的环境，"
            "或在该解释器下执行: pip install torch transformers py2neo numpy"
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建 System 向量索引 (MatReason 语义嵌入)")
    parser.add_argument(
        "--limit",
        type=int,
        default=PYCHARM_CONFIG["limit"],
        help="总条数上限，0=不限制",
    )
    parser.add_argument(
        "--page-size",
        type=int,
        default=PYCHARM_CONFIG["page_size"],
        help="每页从 Neo4j 读取条数",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=PYCHARM_CONFIG["batch_size"],
        help="编码 batch",
    )
    parser.add_argument(
        "--index-dir",
        type=str,
        default=PYCHARM_CONFIG["index_dir"],
        help="输出目录（默认 kg/embeddings/system_index）",
    )
    return parser.parse_args()


def main() -> int:
    _check_deps()

    from kg.matreason_embedding import (
        MatReasonEmbeddingService,
        default_bert_path,
        default_index_dir,
        system_card_text,
    )
    from tools.neo4j_kg import _get_graph
    import numpy as np

    args = _parse_args()
    index_dir = args.index_dir or default_index_dir()
    out = Path(index_dir)
    out.mkdir(parents=True, exist_ok=True)

    logger.info("工作目录: %s", os.getcwd())
    logger.info("解释器: %s", sys.executable)
    logger.info("BERT 路径: %s", default_bert_path())
    logger.info("输出目录: %s", out)
    logger.info(
        "参数: limit=%s page_size=%s batch_size=%s",
        args.limit or "ALL",
        args.page_size,
        args.batch_size,
    )

    g = _get_graph()
    total_in_db = int(g.run(CYPHER_COUNT).evaluate() or 0)
    target = min(total_in_db, args.limit) if args.limit > 0 else total_in_db
    logger.info("Neo4j System 数: %d，本次目标: %d", total_in_db, target)
    if target <= 0:
        logger.error("库中无 System，请先完成 Neo4j 导入。")
        return 1

    svc = MatReasonEmbeddingService()
    try:
        svc.load()
    except Exception as exc:
        logger.error("加载嵌入模型失败: %s", exc)
        logger.error("请检查 MATREASON_BERT_PATH（默认 %s）或 HuggingFace 网络。", default_bert_path())
        return 1

    # 写入 staging，完成后再替换正式索引，避免中途 meta/npy 不一致导致检索挂掉
    staging = out / "_building"
    if staging.exists():
        import shutil

        shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)

    meta_path = staging / "meta.jsonl"
    tmp_emb_path = staging / "embeddings.npy.partial"

    emb_mmap = None
    emb_dim = 0
    n_written = 0
    last_doi = ""
    last_sys = ""
    t0 = time.time()

    with open(meta_path, "w", encoding="utf-8") as meta_f:
        while n_written < target:
            page_limit = min(args.page_size, target - n_written)
            rows = list(
                g.run(
                    CYPHER_PAGE,
                    parameters={
                        "last_doi": last_doi,
                        "last_sys": last_sys,
                        "limit": page_limit,
                    },
                )
            )
            if not rows:
                break

            # 即使本页无有效记录，也必须推进游标，避免死循环
            last_doi = str(rows[-1].get("doi") or last_doi)
            last_sys = str(rows[-1].get("sys_id") or last_sys)

            texts: list[str] = []
            meta_page: list[dict] = []
            for r in rows:
                doi = r.get("doi")
                sys_id = r.get("sys_id")
                if not doi or not sys_id:
                    continue
                # 过滤纯空 structure 段（如 "morphology:  "）
                raw_structs = r.get("structures") or []
                structures = []
                for s in raw_structs:
                    if not isinstance(s, str):
                        continue
                    s_clean = s.strip()
                    if not s_clean:
                        continue
                    # 丢掉仅有字段名、无内容的段，如 "morphology:"
                    if ":" in s_clean and not s_clean.split(":", 1)[1].strip():
                        continue
                    structures.append(s_clean)
                text = system_card_text(
                    doi=str(doi),
                    original_name=str(r.get("original_name") or ""),
                    sys_name=str(r.get("sys_name") or ""),
                    materials=r.get("materials") or [],
                    structures=structures,
                    processes=r.get("processes") or [],
                    performances=r.get("performances") or [],
                )
                texts.append(text)
                meta_page.append(
                    {
                        "doi": str(doi),
                        "sys_id": str(sys_id),
                        "text": text,
                    }
                )

            if not texts:
                logger.warning("本页无有效 System（已推进游标至 %s / %s）", last_doi, last_sys)
                if len(rows) < page_limit:
                    break
                continue

            emb = svc.encode(texts, batch_size=args.batch_size).astype(np.float32)
            if emb_mmap is None:
                emb_dim = int(emb.shape[1])
                emb_mmap = np.lib.format.open_memmap(
                    str(tmp_emb_path),
                    mode="w+",
                    dtype=np.float32,
                    shape=(target, emb_dim),
                )
                logger.info("已创建 memmap 缓存: %s shape=(%d, %d)", tmp_emb_path, target, emb_dim)

            end = n_written + emb.shape[0]
            if end > target:
                emb = emb[: target - n_written]
                meta_page = meta_page[: target - n_written]
                end = target
            emb_mmap[n_written:end] = emb
            for row in meta_page:
                meta_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            meta_f.flush()
            n_written = end

            elapsed = max(time.time() - t0, 1e-6)
            speed = n_written / elapsed
            eta = (target - n_written) / speed if speed > 0 else 0
            logger.info(
                "进度 %d/%d (%.1f%%)  speed=%.1f/s  ETA=%.0fs",
                n_written,
                target,
                100.0 * n_written / target,
                speed,
                eta,
            )

            if len(rows) < page_limit:
                break

    if n_written <= 0 or emb_mmap is None:
        logger.error("未写出任何嵌入，请检查 Neo4j / 模型。")
        return 1

    emb_mmap.flush()
    final = np.asarray(emb_mmap[:n_written]).copy()
    del emb_mmap

    np.save(staging / "embeddings.npy", final)
    if tmp_emb_path.exists():
        try:
            tmp_emb_path.unlink()
        except OSError:
            pass

    with open(meta_path, encoding="utf-8") as f:
        n_meta = sum(1 for line in f if line.strip())
    if n_meta != n_written:
        logger.error("staging 校验失败: meta=%d embeddings=%d，未替换正式索引。", n_meta, n_written)
        return 1
    logger.info("staging 校验通过: embeddings=%d meta=%d dim=%d", n_written, n_meta, emb_dim)

    # 原子替换正式目录中的两个文件
    import shutil

    final_npy = out / "embeddings.npy"
    final_meta = out / "meta.jsonl"
    bak_npy = out / "embeddings.npy.bak"
    bak_meta = out / "meta.jsonl.bak"
    for bak in (bak_npy, bak_meta):
        if bak.exists():
            bak.unlink()
    if final_npy.exists():
        final_npy.replace(bak_npy)
    if final_meta.exists():
        final_meta.replace(bak_meta)
    shutil.move(str(staging / "embeddings.npy"), str(final_npy))
    shutil.move(str(staging / "meta.jsonl"), str(final_meta))
    shutil.rmtree(staging, ignore_errors=True)

    logger.info("完成。索引目录: %s", out)
    logger.info("总耗时: %.1f 分钟", (time.time() - t0) / 60.0)
    logger.info("旧索引已备份为 *.bak（确认检索正常后可手动删除）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
