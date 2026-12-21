"""
E5 dense retrieval over the same system-profile cards as MatSciBERT/BM25.

Model: intfloat/e5-base-v2 (Wang et al., 2022). Query/passage prefixes required.
Index is cached under kg/embeddings/e5_index/ (embeddings.npy + copies meta.jsonl path).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from kg.matreason_embedding import SemanticHit, default_index_dir

logger = logging.getLogger(__name__)

DEFAULT_E5_HF_ID = "intfloat/e5-base-v2"
DEFAULT_E5_LOCAL = Path(__file__).resolve().parents[1] / "e5-base-v2"
DEFAULT_E5_INDEX = str(
    Path(__file__).resolve().parent / "embeddings" / "e5_index"
)


def e5_model_id() -> str:
    env = (os.getenv("E5_MODEL_ID") or "").strip()
    if env:
        return env
    if (DEFAULT_E5_LOCAL / "config.json").is_file():
        return str(DEFAULT_E5_LOCAL)
    return DEFAULT_E5_HF_ID


def e5_index_dir() -> str:
    return (os.getenv("E5_INDEX_DIR") or DEFAULT_E5_INDEX).strip()


def e5_index_available(index_dir: Optional[str] = None) -> bool:
    d = Path(index_dir or e5_index_dir())
    return (d / "embeddings.npy").is_file() and (d / "meta.jsonl").is_file()


def _mean_pool(last_hidden: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    mask = attention_mask.astype(np.float32)[:, :, None]
    summed = (last_hidden * mask).sum(axis=1)
    counts = np.clip(mask.sum(axis=1), 1e-9, None)
    vec = summed / counts
    norms = np.clip(np.linalg.norm(vec, axis=1, keepdims=True), 1e-9, None)
    return vec / norms


@lru_cache(maxsize=1)
def _load_e5_model():
    import torch
    from transformers import AutoModel, AutoTokenizer

    model_id = e5_model_id()
    local_only = Path(model_id).is_dir()
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_only)
    model = AutoModel.from_pretrained(model_id, local_files_only=local_only)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    logger.info("Loaded E5 model %s on %s", model_id, device)
    return tokenizer, model, device


def encode_e5_texts(texts: List[str], *, prefix: str, batch_size: int = 32) -> np.ndarray:
    import torch

    tokenizer, model, device = _load_e5_model()
    vecs: List[np.ndarray] = []
    logger.info("Encoding %d texts with E5 prefix=%s batch_size=%d", len(texts), prefix, batch_size)
    for start in range(0, len(texts), batch_size):
        chunk = [f"{prefix} {t}".strip() for t in texts[start : start + batch_size]]
        enc = tokenizer(
            chunk,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc)
            hidden = out.last_hidden_state.detach().cpu().numpy()
            mask = enc["attention_mask"].detach().cpu().numpy()
        vecs.append(_mean_pool(hidden, mask))
        done = min(start + batch_size, len(texts))
        if done == len(texts) or done % (batch_size * 50) == 0:
            logger.info("E5 encoded %d / %d", done, len(texts))
    if not vecs:
        return np.zeros((0, 768), dtype=np.float32)
    return np.vstack(vecs).astype(np.float32)


def _env_bool_force() -> bool:
    v = (os.getenv("E5_FORCE_REBUILD") or "").strip().lower()
    return v in ("1", "true", "yes", "on")


def build_e5_index(
    *,
    src_index_dir: Optional[str] = None,
    out_dir: Optional[str] = None,
    batch_size: int = 32,
    limit: int = 0,
) -> Path:
    src = Path(src_index_dir or default_index_dir())
    meta_path = src / "meta.jsonl"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Need {meta_path} (build MatSciBERT index first)")

    dest = Path(out_dir or e5_index_dir())
    dest.mkdir(parents=True, exist_ok=True)
    if e5_index_available(str(dest)) and not _env_bool_force():
        logger.info("E5 index already exists at %s — skip rebuild", dest)
        return dest
    texts: List[str] = []
    meta_lines: List[str] = []
    with open(meta_path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            texts.append(str(row.get("text") or ""))
            meta_lines.append(line)
            if limit and len(texts) >= limit:
                break

    logger.info("Encoding %d cards with %s ...", len(texts), e5_model_id())
    emb = encode_e5_texts(texts, prefix="passage:", batch_size=batch_size)
    np.save(dest / "embeddings.npy", emb)
    with open(dest / "meta.jsonl", "w", encoding="utf-8") as f:
        f.write("\n".join(meta_lines) + "\n")
    logger.info("Wrote E5 index to %s shape=%s", dest, emb.shape)
    return dest


@lru_cache(maxsize=1)
def _load_e5_pack(index_dir: str) -> Tuple[np.ndarray, List[dict]]:
    d = Path(index_dir)
    emb = np.load(d / "embeddings.npy")
    meta: List[dict] = []
    with open(d / "meta.jsonl", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                meta.append(json.loads(line))
    if emb.shape[0] != len(meta):
        raise RuntimeError(f"E5 index size mismatch: {emb.shape[0]} vs {len(meta)}")
    return emb, meta


def e5_search_systems(
    query: str,
    *,
    topk: int = 10,
    index_dir: Optional[str] = None,
) -> List[SemanticHit]:
    idx = index_dir or e5_index_dir()
    if not e5_index_available(idx):
        raise FileNotFoundError(
            f"E5 index missing at {idx}. Run: python kg/e5_retrieval.py --build"
        )
    emb, meta = _load_e5_pack(idx)
    q = encode_e5_texts([query], prefix="query:", batch_size=1)[0]
    scores = emb @ q
    k = min(max(topk, 1), scores.shape[0])
    part = np.argpartition(-scores, k - 1)[:k]
    order = part[np.argsort(-scores[part])]
    hits: List[SemanticHit] = []
    for i in order:
        row = meta[int(i)]
        hits.append(
            SemanticHit(
                doi=str(row.get("doi") or ""),
                sys_id=str(row.get("sys_id") or ""),
                score=round(float(scores[int(i)]), 4),
                text=str(row.get("text") or ""),
                score_raw=float(scores[int(i)]),
            )
        )
    return hits


def hits_to_evidence(hits: List[SemanticHit], *, source: str, topk: int) -> List[dict]:
    evidence: List[dict] = []
    for h in hits[:topk]:
        evidence.append(
            {
                "doi": h.doi,
                "sys_id": h.sys_id,
                "semantic_score": round(h.score, 4),
                "retrieval_source": source,
                "system_name": (h.text or "").split(" | ")[1] if " | " in (h.text or "") else "",
                "performances": [(h.text or "")[:400]],
            }
        )
    return evidence


# =============================================================================
# PyCharm 直接运行本文件 = 建 E5 索引（测评阶段可先建；全量 500 题之前必须有完整索引）
# Working directory = 项目根目录；解释器 = conda matllm（需 torch + transformers）
# =============================================================================
RUN_BUILD = True
RUN_BATCH_SIZE = 32
RUN_LIMIT = 0  # 0 = 全部卡片（约 21 万）。测评 R@10 必须用完整索引。
# =============================================================================


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Build or query E5 dense index")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--batch-size", type=int, default=RUN_BATCH_SIZE)
    parser.add_argument("--limit", type=int, default=RUN_LIMIT, help="0 = all cards")
    parser.add_argument("--query", type=str, default="")
    parser.add_argument("--topk", type=int, default=10)
    args = parser.parse_args()
    do_build = args.build or (RUN_BUILD and not args.query)
    if do_build:
        dest = build_e5_index(batch_size=args.batch_size, limit=args.limit)
        print(f"E5 index ready: {dest}")
        return 0
    if args.query:
        for h in e5_search_systems(args.query, topk=args.topk):
            print(f"{h.score:.4f}\t{h.doi}\t{h.sys_id}")
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
