"""
MatReason 语义嵌入：基于 MatSciBERT 权重的句向量 + 余弦相似度检索。

本地目录：MATREASON_BERT_PATH 或 MATSCI_BERT_PATH（兼容）
索引目录：MATREASON_INDEX_DIR 或 MATSCI_INDEX_DIR
HuggingFace 默认：m3rg-iitd/matscibert
"""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_BERT_PATH = r"D:\模型\MatSCIBERT"
DEFAULT_HF_MODEL_ID = "m3rg-iitd/matscibert"
DEFAULT_INDEX_DIR = str(
    Path(__file__).resolve().parent / "embeddings" / "system_index"
)


def _env_first(*names: str, default: Optional[str] = None) -> Optional[str]:
    for name in names:
        value = os.getenv(name)
        if value not in (None, ""):
            return value
    return default


def default_bert_path() -> str:
    return _env_first("MATREASON_BERT_PATH", "MATSCI_BERT_PATH", default=DEFAULT_BERT_PATH) or DEFAULT_BERT_PATH


def default_hf_model_id() -> str:
    return _env_first("MATREASON_BERT_HF_ID", "MATSCI_BERT_HF_ID", default=DEFAULT_HF_MODEL_ID) or DEFAULT_HF_MODEL_ID


def default_index_dir() -> str:
    return _env_first("MATREASON_INDEX_DIR", "MATSCI_INDEX_DIR", default=DEFAULT_INDEX_DIR) or DEFAULT_INDEX_DIR


@dataclass
class SemanticHit:
    doi: str
    sys_id: str
    score: float
    text: str = ""
    score_raw: float = 0.0

    def as_candidate(self) -> dict:
        return {"doi": self.doi, "sys_id": self.sys_id}


def _normalize_doi(doi: str) -> str:
    return (doi or "").strip().lower().replace("doi:", "").replace("/", "")


def card_text_has_performance(text: str) -> bool:
    """索引卡片 performance: 段是否有实质内容。"""
    tl = (text or "").lower()
    marker = "performance:"
    if marker not in tl:
        return False
    rest = tl.split(marker)[-1].strip().strip("|").strip()
    return len(rest) > 2


def calibrate_cosine_scores(raw: np.ndarray, method: str = "minmax") -> np.ndarray:
    """
    将 query 内原始余弦相似度拉伸到更有区分度的尺度。

    高维 L2 归一化向量的内积常挤在 0.85–0.98，min-max / z-score 仅用于
    **同一 query 候选池内的相对排序**，不能跨 query 比较绝对值。
    """
    if raw.size == 0:
        return raw
    if method == "zscore":
        mu = float(raw.mean())
        sd = float(raw.std())
        if sd < 1e-8:
            return np.zeros_like(raw)
        return (raw - mu) / sd
    # default: minmax → [0, 1]
    lo, hi = float(raw.min()), float(raw.max())
    if hi - lo < 1e-8:
        return np.ones_like(raw)
    return (raw - lo) / (hi - lo)


def _dedupe_candidates_by_doi(candidates: list[dict]) -> list[dict]:
    seen: set[str] = set()
    out: list[dict] = []
    for c in candidates:
        nd = _normalize_doi(c["doi"])
        if not nd or nd in seen:
            continue
        seen.add(nd)
        out.append(c)
    return out


def _mmr_select_indices(
    scores: np.ndarray,
    emb: np.ndarray,
    q: np.ndarray,
    k: int,
    lam: float,
) -> list[int]:
    """MMR 多样性选择，返回 emb 行下标列表（长度 ≤ k）。"""
    n = emb.shape[0]
    if n == 0:
        return []
    k = min(k, n)
    selected: list[int] = []
    remaining = list(range(n))
    first = int(np.argmax(scores))
    selected.append(first)
    remaining.remove(first)
    while len(selected) < k and remaining:
        best_i = None
        best_val = -1e9
        for i in remaining:
            rel = float(scores[i])
            div = max(float(emb[i] @ emb[j]) for j in selected)
            val = lam * rel - (1.0 - lam) * div
            if val > best_val:
                best_val = val
                best_i = i
        if best_i is None:
            break
        selected.append(best_i)
        remaining.remove(best_i)
    return selected


def _default_pool_size(topk: int) -> int:
    env = _env_first("MATREASON_SEMANTIC_POOL_SIZE")
    if env:
        try:
            return max(topk, int(env))
        except ValueError:
            pass
    return max(topk * 4, 200)


def _default_mmr_lambda() -> float:
    env = _env_first("MATREASON_MMR_LAMBDA")
    if env:
        try:
            return float(env)
        except ValueError:
            pass
    return 0.72


def index_available(index_dir: Optional[str] = None) -> bool:
    d = Path(index_dir or default_index_dir())
    return (d / "embeddings.npy").is_file() and (d / "meta.jsonl").is_file()


def system_card_text(
    *,
    doi: str = "",
    original_name: str = "",
    sys_name: str = "",
    materials: Optional[Sequence[str]] = None,
    structures: Optional[Sequence[str]] = None,
    processes: Optional[Sequence[str]] = None,
    performances: Optional[Sequence[str]] = None,
) -> str:
    parts = [
        f"study {doi}".strip(),
        original_name or "",
        sys_name or "",
        "materials: " + ", ".join(m for m in (materials or []) if m),
        "structures: " + ", ".join(s for s in (structures or []) if s),
        "processes: " + ", ".join(p for p in (processes or []) if p),
        "performance: " + ", ".join(p for p in (performances or []) if p),
    ]
    return " | ".join(p for p in parts if p)[:2000]


class MatReasonEmbeddingService:
    def __init__(
        self,
        model_path: Optional[str] = None,
        hf_model_id: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.model_path = model_path or default_bert_path()
        self.hf_model_id = hf_model_id or default_hf_model_id()
        self.device = device
        self._tokenizer = None
        self._model = None
        self._device = None

    def _has_local_weights(self) -> bool:
        p = Path(self.model_path)
        return any(
            (p / name).is_file()
            for name in (
                "pytorch_model.bin",
                "model.safetensors",
                "pytorch_model.bin.index.json",
            )
        )

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoTokenizer, BertModel
        except ImportError as exc:
            raise ImportError(
                f"需要 torch / transformers。当前解释器: {sys.executable}。"
                "请在 PyCharm 中选择已安装依赖的解释器。"
            ) from exc

        tok_path = self.model_path if Path(self.model_path).is_dir() else self.hf_model_id
        self._tokenizer = AutoTokenizer.from_pretrained(tok_path)

        if self._has_local_weights():
            logger.info("加载语义嵌入权重: %s", self.model_path)
            self._model = BertModel.from_pretrained(self.model_path)
        else:
            logger.info(
                "本地无权重文件，从 HuggingFace 加载: %s（tokenizer 仍用 %s）",
                self.hf_model_id,
                tok_path,
            )
            self._model = BertModel.from_pretrained(self.hf_model_id)

        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._device = torch.device(dev)
        self._model.to(self._device)
        self._model.eval()

    def encode(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        """返回 L2 归一化后的 [N, hidden] 向量（[CLS]）。"""
        self.load()
        import torch

        assert self._tokenizer is not None and self._model is not None
        out: List[np.ndarray] = []
        texts = [t if (t and t.strip()) else "empty" for t in texts]

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = self._tokenizer(
                list(batch),
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            enc = {k: v.to(self._device) for k, v in enc.items()}
            with torch.no_grad():
                hidden = self._model(**enc).last_hidden_state[:, 0, :]
                hidden = torch.nn.functional.normalize(hidden, p=2, dim=1)
            out.append(hidden.cpu().numpy().astype(np.float32))

        return np.vstack(out) if out else np.zeros((0, 768), dtype=np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


@lru_cache(maxsize=1)
def get_matreason_service() -> MatReasonEmbeddingService:
    return MatReasonEmbeddingService()


def _load_index(index_dir: str) -> tuple[np.ndarray, list[dict]]:
    d = Path(index_dir)
    emb = np.load(d / "embeddings.npy")
    meta: list[dict] = []
    with open(d / "meta.jsonl", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                meta.append(json.loads(line))
    if emb.shape[0] != len(meta):
        raise ValueError(f"索引行数不一致: embeddings={emb.shape[0]} meta={len(meta)}")
    return emb, meta


def save_index(
    index_dir: str,
    embeddings: np.ndarray,
    meta: List[dict],
) -> None:
    d = Path(index_dir)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "embeddings.npy", embeddings.astype(np.float32))
    with open(d / "meta.jsonl", "w", encoding="utf-8") as f:
        for row in meta:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    logger.info("已写入索引 %s (%d 条)", d, len(meta))


def semantic_search_systems(
    query: str,
    topk: int = 20,
    index_dir: Optional[str] = None,
    service: Optional[MatReasonEmbeddingService] = None,
    *,
    pool_size: Optional[int] = None,
    dedup_doi: bool = False,
    deprioritize_empty_performance: bool = False,
    calibrate_scores: bool = False,
    mmr_lambda: Optional[float] = None,
    calibration: str = "minmax",
) -> List[SemanticHit]:
    """
    余弦相似度检索（向量已 L2 归一化，内积 = cosine）。

    可选后处理（用于 B3 语义补证据，**不影响** B2 消融默认行为）:
      - pool_size: 先取更大候选池再重排（默认仅 topk）
      - calibrate_scores: query 内 min-max / z-score，缓解相似度挤在 0.9+ 的问题
      - deprioritize_empty_performance: 有 performance 字段的卡片优先
      - dedup_doi: 每个 DOI 只保留得分最高的一条 system
      - mmr_lambda: MMR 多样性重排（0.72 左右常用）
    """
    index_dir = index_dir or default_index_dir()
    if not index_available(index_dir):
        return []

    refined = any(
        [pool_size, dedup_doi, deprioritize_empty_performance, calibrate_scores, mmr_lambda is not None]
    )
    pool = pool_size if pool_size is not None else (_default_pool_size(topk) if refined else topk)
    pool = max(topk, min(pool, 5000))

    emb, meta = _load_index(index_dir)
    svc = service or get_matreason_service()
    q = svc.encode_one(query)
    scores = emb @ q
    pool = min(pool, len(scores))
    if pool <= 0:
        return []

    idx = np.argpartition(-scores, pool - 1)[:pool]
    raw_pool = scores[idx].astype(np.float64)
    rank_order = np.argsort(-raw_pool)
    idx = idx[rank_order]
    raw_pool = raw_pool[rank_order]

    cal_pool = calibrate_cosine_scores(raw_pool, method=calibration) if calibrate_scores else raw_pool

    candidates: list[dict] = []
    for j, i in enumerate(idx):
        row = meta[int(i)]
        text = str(row.get("text", ""))
        candidates.append(
            {
                "idx": int(i),
                "doi": str(row.get("doi", "")),
                "sys_id": str(row.get("sys_id", "")),
                "text": text,
                "score_raw": float(raw_pool[j]),
                "score_rank": float(cal_pool[j]),
                "has_perf": card_text_has_performance(text),
            }
        )

    if deprioritize_empty_performance:
        with_perf = [c for c in candidates if c["has_perf"]]
        without_perf = [c for c in candidates if not c["has_perf"]]
        candidates = with_perf + without_perf

    if dedup_doi:
        candidates = _dedupe_candidates_by_doi(candidates)

    if mmr_lambda is not None and len(candidates) > 1:
        cand_idx = [c["idx"] for c in candidates]
        sub_emb = emb[cand_idx]
        sub_scores = np.array([c["score_rank"] for c in candidates], dtype=np.float64)
        sel_pos = _mmr_select_indices(sub_scores, sub_emb, q, min(topk, len(candidates)), mmr_lambda)
        candidates = [candidates[p] for p in sel_pos]
    else:
        candidates = candidates[:topk]

    hits: List[SemanticHit] = []
    for c in candidates[:topk]:
        hits.append(
            SemanticHit(
                doi=c["doi"],
                sys_id=c["sys_id"],
                score=c["score_rank"],
                score_raw=c["score_raw"],
                text=c["text"],
            )
        )
    return hits


def semantic_search_for_merge(
    query: str,
    topk: int = 50,
    index_dir: Optional[str] = None,
    service: Optional[MatReasonEmbeddingService] = None,
) -> List[SemanticHit]:
    """
    B3 语义补证据专用：大候选池 + 分数校准 + DOI 去重 + 性能字段优先 + MMR。
    B2 消融请继续用 semantic_search_systems() 默认参数。
    """
    return semantic_search_systems(
        query,
        topk=topk,
        index_dir=index_dir,
        service=service,
        pool_size=_default_pool_size(topk),
        dedup_doi=True,
        deprioritize_empty_performance=True,
        calibrate_scores=True,
        mmr_lambda=_default_mmr_lambda(),
        calibration="minmax",
    )


# 向后兼容旧名称
MatSciBERTEmbeddingService = MatReasonEmbeddingService
get_matsci_service = get_matreason_service
