#!/usr/bin/env python
"""
Figure S3 数据：K-means 聚类预筛对 B2 语义检索的敏感性（k 与 n_probe）。

对比：
  - Full-scan：全库余弦 Top-K（基线）
  - Cluster-prefilter：先选最近 n_probe 个簇，再在簇内向量检索

输出：tests/evaluation/results/cluster_sensitivity_<timestamp>/sensitivity_grid.json

PyCharm 直接 Run（改 RUN_*）或命令行:
  python tests/evaluation/run_cluster_sensitivity.py
  python tests/evaluation/run_cluster_sensitivity.py --limit 100

跑完后出图:
  python tests/evaluation/results/figures/plot_figS3_cluster.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
    index_available,
    semantic_search_systems,
)
from metrics import build_gold_keys, recall_at_k
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import run_table1_fixed as t1  # noqa: E402

# =============================================================================
# PyCharm 默认
# =============================================================================
RUN_DATASET = EVAL_DIR / "eval_combined_benchmark_2000.jsonl"
RUN_INDEX = ROOT / "kg" / "embeddings" / "system_index"
RUN_LIMIT = 200          # 敏感性图用 100–200 条即可；0=全量
RUN_TOPK = 50
RUN_SEED = 42
RUN_K_LIST = [16, 32, 64, 128, 256]
RUN_N_PROBE_LIST = [1, 2, 3, 5, 8]
RUN_DEFAULT_K = 64
RUN_DEFAULT_N_PROBE = 3
# =============================================================================


def _load_index(index_dir: str) -> tuple[np.ndarray, list[dict]]:
    from kg.matreason_embedding import _load_index as load_idx

    return load_idx(index_dir)


def _fit_clusters(emb: np.ndarray, n_clusters: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    n_clusters = min(n_clusters, max(2, emb.shape[0] // 10))
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    labels = km.fit_predict(emb)
    centroids = np.array([emb[labels == c].mean(axis=0) for c in range(n_clusters)])
    centroids = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-9)
    return labels, centroids


def _cluster_search(
    q: np.ndarray,
    emb: np.ndarray,
    meta: list[dict],
    labels: np.ndarray,
    centroids: np.ndarray,
    topk: int,
    n_probe: int,
) -> tuple[list[tuple[str, str]], float]:
    t0 = time.perf_counter()
    c_scores = centroids @ q
    probe_ids = np.argsort(-c_scores)[: max(1, n_probe)]
    mask = np.isin(labels, probe_ids)
    sub_emb = emb[mask]
    if sub_emb.size == 0:
        return [], (time.perf_counter() - t0) * 1000

    scores = sub_emb @ q
    k = min(topk, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    global_idx = np.where(mask)[0][idx]
    keys = [
        (str(meta[i].get("doi", "")), str(meta[i].get("sys_id", "")))
        for i in global_idx
    ]
    return keys, (time.perf_counter() - t0) * 1000


def _full_search(
    query: str,
    topk: int,
    index_dir: str,
    svc: MatReasonEmbeddingService,
) -> tuple[list[tuple[str, str]], float]:
    t0 = time.perf_counter()
    hits = semantic_search_systems(query, topk=topk, index_dir=index_dir, service=svc)
    keys = [(h.doi, h.sys_id) for h in hits]
    return keys, (time.perf_counter() - t0) * 1000


def _eval_grid(
    *,
    items: list,
    emb: np.ndarray,
    meta: list[dict],
    index_dir: str,
    svc: MatReasonEmbeddingService,
    k_list: List[int],
    n_probe_list: List[int],
    topk: int,
    seed: int,
) -> dict:
    # 预编码 query + full-scan 基线（每条 query 只算一次）
    print("Precomputing full-scan baseline …")
    per_query: List[dict] = []
    for i, item in enumerate(items, 1):
        query = item.template_query.strip()
        if not query:
            continue
        gold = build_gold_keys(item.gold_doi, item.gold_sys_id)
        q = svc.encode_one(query)
        fkeys, flt = _full_search(query, topk, index_dir, svc)
        per_query.append({
            "id": item.id,
            "q": q,
            "gold": gold,
            "full_keys": fkeys,
            "full_r10": recall_at_k(fkeys, gold, k=10),
            "full_lat_ms": flt,
        })
        if i % 50 == 0:
            print(f"  full-scan [{i}/{len(items)}]")

    full_r10 = [x["full_r10"] for x in per_query if x["full_r10"] is not None]
    full_lat = [x["full_lat_ms"] for x in per_query]
    baseline = {
        "R@10": round(sum(full_r10) / len(full_r10), 4) if full_r10 else None,
        "latency_ms_mean": round(sum(full_lat) / len(full_lat), 2) if full_lat else None,
    }
    print(f"Full-scan baseline R@10={baseline['R@10']}, latency={baseline['latency_ms_mean']} ms")

    # 按 k 缓存 labels/centroids
    cluster_cache: Dict[int, tuple] = {}
    silhouette: Dict[int, float] = {}

    sweep_k: List[dict] = []
    for k in k_list:
        print(f"Fitting KMeans k={k} …")
        labels, centroids = _fit_clusters(emb, k, seed)
        cluster_cache[k] = (labels, centroids)
        sil_n = min(5000, emb.shape[0])
        rng = np.random.default_rng(seed)
        sil_idx = rng.choice(emb.shape[0], size=sil_n, replace=False)
        silhouette[k] = round(
            float(silhouette_score(emb[sil_idx], labels[sil_idx], sample_size=min(2000, sil_n))),
            4,
        )

        r10s: List[float] = []
        lats: List[float] = []
        n_probe = RUN_DEFAULT_N_PROBE
        labels, centroids = cluster_cache[k]
        for row in per_query:
            keys, clt = _cluster_search(
                row["q"], emb, meta, labels, centroids, topk, n_probe,
            )
            r = recall_at_k(keys, row["gold"], k=10)
            if r is not None:
                r10s.append(r)
            lats.append(clt)

        sweep_k.append({
            "k": k,
            "n_probe": n_probe,
            "silhouette": silhouette[k],
            "R@10": round(sum(r10s) / len(r10s), 4) if r10s else None,
            "latency_ms_mean": round(sum(lats) / len(lats), 2) if lats else None,
            "recall_retention": round(
                (sum(r10s) / len(r10s)) / max(baseline["R@10"] or 1e-9, 1e-9), 4
            ) if r10s and baseline["R@10"] else None,
            "speedup": round(
                (baseline["latency_ms_mean"] or 1) / max(sum(lats) / len(lats), 1e-6), 2
            ) if lats else None,
        })
        print(f"  k={k} n_probe={n_probe} R@10={sweep_k[-1]['R@10']} retention={sweep_k[-1]['recall_retention']}")

    sweep_nprobe: List[dict] = []
    k_fixed = RUN_DEFAULT_K
    if k_fixed not in cluster_cache:
        labels, centroids = _fit_clusters(emb, k_fixed, seed)
        cluster_cache[k_fixed] = (labels, centroids)
    labels, centroids = cluster_cache[k_fixed]

    for n_probe in n_probe_list:
        r10s, lats = [], []
        for row in per_query:
            keys, clt = _cluster_search(
                row["q"], emb, meta, labels, centroids, topk, n_probe,
            )
            r = recall_at_k(keys, row["gold"], k=10)
            if r is not None:
                r10s.append(r)
            lats.append(clt)
        sweep_nprobe.append({
            "k": k_fixed,
            "n_probe": n_probe,
            "R@10": round(sum(r10s) / len(r10s), 4) if r10s else None,
            "latency_ms_mean": round(sum(lats) / len(lats), 2) if lats else None,
            "recall_retention": round(
                (sum(r10s) / len(r10s)) / max(baseline["R@10"] or 1e-9, 1e-9), 4
            ) if r10s and baseline["R@10"] else None,
            "speedup": round(
                (baseline["latency_ms_mean"] or 1) / max(sum(lats) / len(lats), 1e-6), 2
            ) if lats else None,
        })
        print(f"  k={k_fixed} n_probe={n_probe} R@10={sweep_nprobe[-1]['R@10']} speedup={sweep_nprobe[-1]['speedup']}")

    return {
        "n_queries": len(per_query),
        "topk": topk,
        "default_k": k_fixed,
        "default_n_probe": RUN_DEFAULT_N_PROBE,
        "full_scan": baseline,
        "sweep_k_at_fixed_n_probe": sweep_k,
        "sweep_n_probe_at_fixed_k": sweep_nprobe,
        "silhouette_by_k": silhouette,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Cluster prefilter sensitivity for Fig S3")
    parser.add_argument("--dataset", type=Path, default=RUN_DATASET)
    parser.add_argument("--index-dir", type=Path, default=RUN_INDEX)
    parser.add_argument("--limit", type=int, default=RUN_LIMIT)
    parser.add_argument("--topk", type=int, default=RUN_TOPK)
    parser.add_argument("--seed", type=int, default=RUN_SEED)
    parser.add_argument("--k-list", type=str, default=",".join(map(str, RUN_K_LIST)))
    parser.add_argument("--n-probe-list", type=str, default=",".join(map(str, RUN_N_PROBE_LIST)))
    args = parser.parse_args()

    k_list = [int(x) for x in args.k_list.split(",") if x.strip()]
    n_probe_list = [int(x) for x in args.n_probe_list.split(",") if x.strip()]

    if not args.dataset.is_file():
        print(f"[ERROR] Dataset not found: {args.dataset}")
        return 1
    index_dir = str(args.index_dir)
    if not index_available(index_dir):
        print(f"[ERROR] Index not found: {index_dir}")
        return 1

    emb, meta = _load_index(index_dir)
    print(f"Index: {emb.shape[0]} systems, dim={emb.shape[1]}")

    card_index = t1.load_card_index(args.index_dir)
    items = t1.load_dataset(args.dataset, card_index, limit=args.limit)
    svc = MatReasonEmbeddingService()
    svc.load()

    t0 = time.perf_counter()
    payload = _eval_grid(
        items=items,
        emb=emb,
        meta=meta,
        index_dir=index_dir,
        svc=svc,
        k_list=k_list,
        n_probe_list=n_probe_list,
        topk=args.topk,
        seed=args.seed,
    )
    payload["runtime_sec"] = round(time.perf_counter() - t0, 1)

    out_dir = EVAL_DIR / "results" / f"cluster_sensitivity_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "sensitivity_grid.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")
    print("Next: python tests/evaluation/results/figures/plot_figS3_cluster.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
