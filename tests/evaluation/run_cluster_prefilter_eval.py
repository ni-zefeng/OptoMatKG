#!/usr/bin/env python
"""
聚类预筛消融：全库余弦检索 vs 簇内检索

对比 B2 语义检索在「全扫描」与「先选最近 n_probe 个簇、再在簇内 Top-K」下的
R@10 与平均延迟。

用法:
  python tests/evaluation/run_cluster_prefilter_eval.py
  python tests/evaluation/run_cluster_prefilter_eval.py --n-clusters 64 --n-probe 3 --limit 30
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_SUB = EVAL_DIR / "results"
ROOT = EVAL_DIR.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))
if str(RESULTS_SUB) not in sys.path:
    sys.path.insert(0, str(RESULTS_SUB))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from kg.matreason_embedding import (
    MatReasonEmbeddingService,
    default_index_dir,
    index_available,
    semantic_search_systems,
)
from metrics import build_gold_keys, recall_at_k, retrieved_keys_from_rows
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import run_table1_fixed as t1  # noqa: E402

DEFAULT_DATASET = EVAL_DIR / "eval_combined_benchmark.jsonl"
DEFAULT_INDEX = ROOT / "kg" / "embeddings" / "system_index"


def _load_index(index_dir: str) -> tuple[np.ndarray, list[dict]]:
    from kg.matreason_embedding import _load_index as load_idx

    return load_idx(index_dir)


def _cluster_search(
    query: str,
    emb: np.ndarray,
    meta: list[dict],
    labels: np.ndarray,
    centroids: np.ndarray,
    svc: MatReasonEmbeddingService,
    topk: int,
    n_probe: int,
) -> tuple[list[tuple[str, str]], float]:
    """Return (retrieved_keys, latency_ms)."""
    t0 = time.perf_counter()
    q = svc.encode_one(query)
    # nearest clusters
    c_scores = centroids @ q
    probe_ids = np.argsort(-c_scores)[: max(1, n_probe)]
    mask = np.isin(labels, probe_ids)
    sub_emb = emb[mask]
    sub_meta = [m for m, keep in zip(meta, mask) if keep]
    if sub_emb.size == 0:
        return [], (time.perf_counter() - t0) * 1000

    scores = sub_emb @ q
    k = min(topk, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    keys = [
        (str(sub_meta[i].get("doi", "")), str(sub_meta[i].get("sys_id", "")))
        for i in idx
    ]
    return keys, (time.perf_counter() - t0) * 1000


def _full_search_keys(
    query: str,
    topk: int,
    index_dir: str,
    svc: MatReasonEmbeddingService,
) -> tuple[list[tuple[str, str]], float]:
    t0 = time.perf_counter()
    hits = semantic_search_systems(query, topk=topk, index_dir=index_dir, service=svc)
    keys = [(h.doi, h.sys_id) for h in hits]
    return keys, (time.perf_counter() - t0) * 1000


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--n-clusters", type=int, default=64)
    parser.add_argument("--n-probe", type=int, default=3)
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.dataset.is_file():
        print(f"[ERROR] Dataset not found: {args.dataset}")
        return 1

    index_dir = str(args.index_dir)
    if not index_available(index_dir):
        print(f"[ERROR] Index not found: {index_dir}")
        return 1

    emb, meta = _load_index(index_dir)
    print(f"Index: {emb.shape[0]} systems, dim={emb.shape[1]}")

    n_clusters = min(args.n_clusters, max(2, emb.shape[0] // 10))
    km = KMeans(n_clusters=n_clusters, random_state=args.seed, n_init=10)
    labels = km.fit_predict(emb)
    centroids = np.array([emb[labels == c].mean(axis=0) for c in range(n_clusters)])
    centroids = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-9)

    # subsample for silhouette (large index)
    sil_n = min(5000, emb.shape[0])
    rng = np.random.default_rng(args.seed)
    sil_idx = rng.choice(emb.shape[0], size=sil_n, replace=False)
    sil = float(silhouette_score(emb[sil_idx], labels[sil_idx], sample_size=min(2000, sil_n)))

    card_index = t1.load_card_index(args.index_dir)
    items = t1.load_dataset(args.dataset, card_index, limit=args.limit)
    svc = MatReasonEmbeddingService()
    svc.load()

    full_r10: list[float] = []
    cluster_r10: list[float] = []
    full_lat: list[float] = []
    cluster_lat: list[float] = []

    for i, item in enumerate(items, 1):
        query = item.template_query.strip()
        if not query:
            continue
        gold = build_gold_keys(item.gold_doi, item.gold_sys_id)

        fkeys, flt = _full_search_keys(query, args.topk, index_dir, svc)
        ckeys, clt = _cluster_search(
            query, emb, meta, labels, centroids, svc,
            topk=args.topk, n_probe=args.n_probe,
        )

        r_full = recall_at_k(fkeys, gold, k=10)
        r_cluster = recall_at_k(ckeys, gold, k=10)
        if r_full is not None:
            full_r10.append(r_full)
        if r_cluster is not None:
            cluster_r10.append(r_cluster)
        full_lat.append(flt)
        cluster_lat.append(clt)

        if i % 25 == 0 or i == len(items):
            print(f"  [{i}/{len(items)}] full R@10={r_full} cluster R@10={r_cluster}", flush=True)

    summary = {
        "n_queries": len(full_r10),
        "n_clusters": n_clusters,
        "n_probe": args.n_probe,
        "silhouette_subsample": round(sil, 4),
        "full_scan": {
            "R@10": round(sum(full_r10) / len(full_r10), 4) if full_r10 else None,
            "latency_ms_mean": round(sum(full_lat) / len(full_lat), 2) if full_lat else None,
        },
        "cluster_prefilter": {
            "R@10": round(sum(cluster_r10) / len(cluster_r10), 4) if cluster_r10 else None,
            "latency_ms_mean": round(sum(cluster_lat) / len(cluster_lat), 2) if cluster_lat else None,
        },
        "speedup_ratio": round(
            (sum(full_lat) / len(full_lat)) / max(sum(cluster_lat) / len(cluster_lat), 1e-6),
            2,
        ) if full_lat and cluster_lat else None,
        "recall_retention": round(
            (sum(cluster_r10) / len(cluster_r10)) / max(sum(full_r10) / len(full_r10), 1e-6),
            4,
        ) if full_r10 and cluster_r10 else None,
    }

    out_dir = EVAL_DIR / "results" / f"cluster_ablation_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "cluster_prefilter_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
