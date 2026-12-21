#!/usr/bin/env python
"""
MatBERT 材料嵌入聚类评估（单文件，无额外依赖模块）

评估逻辑
--------
1. 读取 CSV（material + domain [+ reason]）
2. 构造嵌入文本（formula / formula+reason / formula+domain）
3. 各 BERT 模型 mean-pooling → L2 归一化向量
4. 用 domain 作为「真值标签」，计算聚类指标：
   - Silhouette / 分离比 / kNN 纯度：同 domain 是否更近
5. UMAP/t-SNE 降维作图

classify_material_domain() 仅在 CSV **没有 domain 列** 且未传 --no-auto-domain 时
作为回退，按化学式规则猜测 domain。你已有 DeepSeek 标注 CSV 时不会用到它。

用法:
  python eval_material_clustering.py
  python eval_material_clustering.py --models MatBERT-MATTER-200W,MatBERT-base,MatSciBERT
  python eval_material_clustering.py --embed-mode both
"""

from __future__ import annotations

import argparse
import json
import os
import re
import warnings
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

warnings.filterwarnings("ignore")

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

DOMAIN_STYLE: Dict[str, Dict[str, str]] = {
    DOMAIN_ENERGY: {"marker": "o", "color": "#1f77b4"},
    DOMAIN_ELECTRONICS: {"marker": "s", "color": "#ff7f0e"},
    DOMAIN_MAGNETIC: {"marker": "^", "color": "#9467bd"},
    DOMAIN_SUPERCONDUCTOR: {"marker": "D", "color": "#d62728"},
    DOMAIN_CATALYSIS: {"marker": "v", "color": "#2ca02c"},
    DOMAIN_STRUCTURAL: {"marker": "X", "color": "#8c564b"},
    DOMAIN_REAGENTS: {"marker": ".", "color": "#7f7f7f"},
}

_DOMAIN_ALIASES: Dict[str, str] = {
    "2d tmds": DOMAIN_ELECTRONICS, "traditional semiconductors": DOMAIN_ELECTRONICS,
    "carbon & 2d materials": DOMAIN_ELECTRONICS, "perovskite": DOMAIN_ELECTRONICS,
    "battery cathode/anode": DOMAIN_ENERGY, "ceramics & oxides": DOMAIN_STRUCTURAL,
    "chalcogenides": DOMAIN_ELECTRONICS, "other": DOMAIN_REAGENTS,
    "electronics & thermoelectrics": DOMAIN_ELECTRONICS,
    "multiferroic & spintronic": DOMAIN_MAGNETIC,
    "temperature & hard materials": DOMAIN_STRUCTURAL,
    "energy storage & conversion": DOMAIN_ENERGY,
    "superconductors & strongly correlated": DOMAIN_SUPERCONDUCTOR,
    "catalysis & electrocatalysis": DOMAIN_CATALYSIS,
    "reagents & other": DOMAIN_REAGENTS,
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
    if "energy storage" in lower or "battery" in lower:
        return DOMAIN_ENERGY
    if "thermoelectric" in lower or "semiconductor" in lower or "electronic" in lower:
        return DOMAIN_ELECTRONICS
    if "magnetic" in lower or "multiferroic" in lower or "spintronic" in lower:
        return DOMAIN_MAGNETIC
    if "superconduct" in lower or "strongly correlated" in lower:
        return DOMAIN_SUPERCONDUCTOR
    if "catalys" in lower:
        return DOMAIN_CATALYSIS
    if "structural" in lower or "hard material" in lower or "ceramic" in lower:
        return DOMAIN_STRUCTURAL
    return DOMAIN_REAGENTS


def classify_material_domain(formula: str) -> str:
    """
    回退用：仅当 CSV 无 domain 列时，按化学式规则猜测功能域（精度有限）。
    已有 material_domains_deepseek.csv 时不会调用。
    """
    f = re.sub(r"\s+", "", str(formula).strip())
    fl = f.lower()
    if re.search(r"\(NO3\)|\(Cl\)|\(OH\)", f):
        return DOMAIN_REAGENTS
    if re.search(r"Li", f):
        return DOMAIN_ENERGY
    if re.search(r"CuO", f):
        return DOMAIN_SUPERCONDUCTOR
    if re.match(r"^(Ga|In|Si|Ge)(As|N|P)?$", f, re.I) or f in {"ZnO", "MoS2", "GaAs", "CdTe"}:
        return DOMAIN_ELECTRONICS
    if re.search(r"Fe14B|Fe3O4", f, re.I):
        return DOMAIN_MAGNETIC
    if re.match(r"^(Pt|Pd|Ru|Rh|Ir|Au)$", f, re.I) or f in {"TiO2", "CeO2"}:
        return DOMAIN_CATALYSIS
    if re.search(r"O\d*$", f):
        return DOMAIN_STRUCTURAL
    return DOMAIN_REAGENTS

# ===== 默认路径（AutoDL）=====
DEFAULT_CSV_PATH = r"/root/autodl-tmp/material_domains_deepseek.csv"
DEFAULT_OUTPUT_DIR = r"/root/autodl-tmp/cluster_eval"

# 待评估模型：(显示名称, 模型路径, 分词器路径或 None)
# 第三项：模型目录缺少 tokenizer 时，指定 fallback（如 ESimCSE 只有权重）
MATBERT_BASE = r"/root/autodl-tmp/model/matbert-base-cased"
MATSCIBERT_BASE = r"/root/autodl-tmp/model/MatSCIBERT"
BERT_BASE = r"/root/autodl-tmp/model/bert-base-cased"

DEFAULT_MODELS: List[Tuple[str, str, Optional[str]]] = [
    ("MatBERT-MATTER-200W", r"/root/autodl-tmp/code/test/model_matter/checkpoint-180000", MATBERT_BASE),
    ("MatBERT-base", MATBERT_BASE, None),
    ("MatSciBERT", MATSCIBERT_BASE, None),
    ("BERT-base", BERT_BASE, None),
    ("MatBERT-MATTER-old", r"/root/autodl-tmp/code/test/model_matter", MATBERT_BASE),
    ("MatBERT-2D", r"/root/autodl-tmp/model/matbert-2d", MATBERT_BASE),
    ("MatSciBERT-2D", r"/root/autodl-tmp/model/matscibert-2d", MATSCIBERT_BASE),
    ("MatBERT-ESimCSE", r"/root/autodl-tmp/model/matbert-esimcse", MATBERT_BASE),
]

MATERIAL_COL_CANDIDATES = ("material", "mp_id", "formula", "name", "mat_name", "composition")
DOMAIN_COL_CANDIDATES = ("domain", "category", "class", "material_category", "mat_class", "field")


def _parse_model_entry(entry) -> Tuple[str, str, Optional[str]]:
    if len(entry) == 2:
        return entry[0], entry[1], None
    return entry[0], entry[1], entry[2]


def _load_tokenizer_safe(model_path: str, tokenizer_path: Optional[str] = None):
    """加载分词器；模型目录缺文件时尝试 tokenizer_path 或 vocab.txt。"""
    from transformers import BertTokenizer

    candidates: List[str] = []
    for p in (tokenizer_path, model_path):
        if p and p not in candidates:
            candidates.append(p)

    errors: List[str] = []
    for cand in candidates:
        if not os.path.isdir(cand):
            errors.append(f"目录不存在: {cand}")
            continue
        try:
            tok = AutoTokenizer.from_pretrained(cand)
            if cand != model_path:
                print(f"  ℹ 分词器来自: {cand}")
            return tok
        except Exception as e:
            errors.append(f"AutoTokenizer({cand}): {e}")

        vocab = os.path.join(cand, "vocab.txt")
        if os.path.isfile(vocab):
            try:
                tok = BertTokenizer(vocab_file=vocab)
                print(f"  ℹ 分词器来自 vocab.txt: {vocab}")
                return tok
            except Exception as e:
                errors.append(f"BertTokenizer({vocab}): {e}")

    raise RuntimeError(
        f"无法加载 tokenizer（模型路径: {model_path}）:\n  " + "\n  ".join(errors)
    )


def load_bert_encoder(model_path: str, tokenizer_path: Optional[str] = None):
    tokenizer = _load_tokenizer_safe(model_path, tokenizer_path)
    model = AutoModel.from_pretrained(model_path)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    return tokenizer, model, device


def encode_texts(
    texts: Sequence[str],
    tokenizer,
    model,
    device,
    batch_size: int = 32,
    max_length: int = 64,
) -> np.ndarray:
    """Mean pooling + L2 归一化，返回 [N, hidden] 嵌入。"""
    all_emb: List[np.ndarray] = []
    texts = [t if (t and str(t).strip()) else "empty" for t in texts]

    for i in tqdm(range(0, len(texts), batch_size), desc="编码嵌入"):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            list(batch),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc)
            hidden = out.last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).expand(hidden.size()).float()
            pooled = torch.sum(hidden * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        all_emb.append(pooled.cpu().numpy().astype(np.float32))

    return np.vstack(all_emb) if all_emb else np.zeros((0, 768), dtype=np.float32)


def detect_columns(df: pd.DataFrame, material_col: Optional[str], domain_col: Optional[str]) -> Tuple[str, Optional[str]]:
    cols_lower = {c.lower(): c for c in df.columns}

    if material_col and material_col in df.columns:
        mat_col = material_col
    else:
        mat_col = next((cols_lower[c] for c in MATERIAL_COL_CANDIDATES if c in cols_lower), df.columns[0])

    dom_col = None
    if domain_col and domain_col in df.columns:
        dom_col = domain_col
    else:
        dom_col = next((cols_lower[c] for c in DOMAIN_COL_CANDIDATES if c in cols_lower), None)

    return mat_col, dom_col


def load_materials(
    csv_path: str,
    material_col: Optional[str] = None,
    domain_col: Optional[str] = None,
    auto_domain: bool = True,
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"CSV 为空: {csv_path}")

    mat_col, dom_col = detect_columns(df, material_col, domain_col)
    out = pd.DataFrame()
    out["material"] = df[mat_col].astype(str).str.strip()
    out = out[out["material"].ne("") & out["material"].ne("nan")].copy()

    if dom_col:
        out["domain"] = df.loc[out.index, dom_col].astype(str).str.strip().map(normalize_domain)
        if "reason" in df.columns:
            out["reason"] = df.loc[out.index, "reason"].astype(str)
    elif auto_domain:
        out["domain"] = out["material"].map(classify_material_domain)
        print("  ℹ CSV 无 domain 列，已按化学式规则自动推断领域")
    else:
        raise ValueError(
            "CSV 中未找到 domain/category 列。请添加领域列，或使用 --auto-domain（默认开启）。"
        )

    out = out.drop_duplicates(subset=["material"]).reset_index(drop=True)
    return out


def _clean_reason(reason: str) -> str:
    r = str(reason).strip()
    if not r or r.lower() in {"nan", "none"}:
        return ""
    return r


def build_embed_texts(df: pd.DataFrame, mode: str) -> List[str]:
    """
    构造送入 BERT 的文本。
    - formula:           仅化学式
    - formula_reason:    化学式 + DeepSeek 标注 reason（推荐）
    - formula_domain:    化学式 + domain 标签
    """
    texts: List[str] = []
    for _, row in df.iterrows():
        mat = str(row["material"]).strip()
        if mode == "formula":
            texts.append(mat)
        elif mode == "formula_reason":
            reason = _clean_reason(row.get("reason", ""))
            if reason:
                texts.append(f"{mat}. {reason}")
            else:
                domain = str(row.get("domain", "")).strip()
                texts.append(f"{mat}. {domain}" if domain else mat)
        elif mode == "formula_domain":
            domain = str(row.get("domain", "")).strip()
            texts.append(f"{mat}. {domain}" if domain else mat)
        else:
            raise ValueError(f"未知 embed-mode: {mode}")
    return texts


def resolve_embed_modes(df: pd.DataFrame, embed_mode: str) -> List[str]:
    if embed_mode == "both":
        return ["formula", "formula_reason"]
    if embed_mode == "auto":
        return ["formula_reason"] if "reason" in df.columns else ["formula"]
    return [embed_mode]


def reduce_to_2d(embeddings: np.ndarray, method: str = "umap", seed: int = 42) -> np.ndarray:
    if method == "umap":
        try:
            import umap
            reducer = umap.UMAP(n_components=2, random_state=seed, n_neighbors=15, min_dist=0.1)
            return reducer.fit_transform(embeddings)
        except ImportError:
            print("  ⚠ 未安装 umap-learn，回退到 t-SNE")
            method = "tsne"

    perplexity = min(30, max(5, len(embeddings) // 4))
    tsne = TSNE(n_components=2, random_state=seed, perplexity=perplexity, init="pca")
    return tsne.fit_transform(embeddings)


def compute_clustering_metrics(
    embeddings: np.ndarray,
    domains: Sequence[str],
    k: int = 5,
) -> Dict[str, float]:
    domains = list(domains)
    unique_domains = sorted(set(domains))
    n_samples = len(domains)
    n_domains = len(unique_domains)

    # 将 domain 映射为整数标签
    label_map = {d: i for i, d in enumerate(unique_domains)}
    labels = np.array([label_map[d] for d in domains])

    metrics: Dict[str, float] = {
        "n_samples": float(n_samples),
        "n_domains": float(n_domains),
    }

    if n_samples >= 3 and n_domains >= 2 and n_domains < n_samples:
        metrics["silhouette"] = float(silhouette_score(embeddings, labels, metric="cosine"))
        metrics["calinski_harabasz"] = float(calinski_harabasz_score(embeddings, labels))
        metrics["davies_bouldin"] = float(davies_bouldin_score(embeddings, labels))
        metrics["nmi_kmeans"] = float(
            normalized_mutual_info_score(labels, _kmeans_labels(embeddings, n_domains))
        )
        metrics["ari_kmeans"] = float(
            adjusted_rand_score(labels, _kmeans_labels(embeddings, n_domains))
        )

    # 领域内 / 领域间余弦相似度
    sim_matrix = embeddings @ embeddings.T
    intra_sims: List[float] = []
    inter_sims: List[float] = []
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            if domains[i] == domains[j]:
                intra_sims.append(float(sim_matrix[i, j]))
            else:
                inter_sims.append(float(sim_matrix[i, j]))

    mean_intra = float(np.mean(intra_sims)) if intra_sims else 0.0
    mean_inter = float(np.mean(inter_sims)) if inter_sims else 0.0
    metrics["mean_intra_domain_sim"] = mean_intra
    metrics["mean_inter_domain_sim"] = mean_inter
    metrics["separation_ratio"] = mean_intra / (mean_inter + 1e-8)

    # k-NN 领域纯度
    k_eff = min(k, n_samples - 1)
    if k_eff >= 1:
        nn = NearestNeighbors(n_neighbors=k_eff + 1, metric="cosine")
        nn.fit(embeddings)
        _, indices = nn.kneighbors(embeddings)
        indices = np.atleast_2d(indices)
        purity_hits = 0
        for i, neighbors in enumerate(indices):
            row = np.asarray(neighbors).ravel()
            neighbor_domains = [domains[j] for j in row[1:]]
            purity_hits += sum(1 for d in neighbor_domains if d == domains[i])
        metrics[f"knn_{k_eff}_purity"] = purity_hits / (n_samples * k_eff)

    return metrics


def _kmeans_labels(embeddings: np.ndarray, n_clusters: int) -> np.ndarray:
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    return km.fit_predict(embeddings)


def print_domain_stats(df: pd.DataFrame) -> None:
    counts = df["domain"].value_counts()
    print("\n[材料领域分布]")
    for dom, cnt in counts.items():
        print(f"  {dom:<30} {cnt:>4} 条")
    print(f"  {'合计':<30} {len(df):>4} 条")


def print_metrics(name: str, metrics: Dict[str, float]) -> None:
    print(f"\n[{name} 聚类指标]")
    print(f"  样本数 / 领域数:     {int(metrics['n_samples'])} / {int(metrics['n_domains'])}")
    if "silhouette" in metrics:
        print(f"  Silhouette (↑):      {metrics['silhouette']:.4f}")
        print(f"  Calinski-Harabasz (↑): {metrics['calinski_harabasz']:.2f}")
        print(f"  Davies-Bouldin (↓):  {metrics['davies_bouldin']:.4f}")
        print(f"  NMI (k-means):       {metrics['nmi_kmeans']:.4f}")
        print(f"  ARI (k-means):       {metrics['ari_kmeans']:.4f}")
    print(f"  领域内平均相似度 (↑): {metrics['mean_intra_domain_sim']:.4f}")
    print(f"  领域间平均相似度 (↓): {metrics['mean_inter_domain_sim']:.4f}")
    print(f"  分离比 (↑):           {metrics['separation_ratio']:.4f}")
    for k, v in metrics.items():
        if k.startswith("knn_") and k.endswith("_purity"):
            print(f"  {k} (↑):              {v:.4f}")


def plot_embedding_space(
    coords_2d: np.ndarray,
    df: pd.DataFrame,
    title: str,
    output_path: str,
    annotate: bool = False,
    max_annotations: int = 40,
) -> None:
    plt.figure(figsize=(12, 9), dpi=120)
    groups: Dict[str, List[int]] = defaultdict(list)
    for idx, dom in enumerate(df["domain"]):
        groups[dom].append(idx)

    handles: List[Line2D] = []
    labels: List[str] = []

    for dom in sorted(groups.keys()):
        style = DOMAIN_STYLE.get(dom, DOMAIN_STYLE[DOMAIN_REAGENTS])
        idxs = groups[dom]
        xs = coords_2d[idxs, 0]
        ys = coords_2d[idxs, 1]
        plt.scatter(
            xs, ys,
            marker=style["marker"],
            color=style["color"],
            s=60,
            alpha=0.85,
            edgecolors="white",
            linewidths=0.4,
        )
        handles.append(
            Line2D([0], [0], marker=style["marker"], color=style["color"],
                   linestyle="None", markersize=8)
        )
        labels.append(f"{dom} ({len(idxs)})")

    if annotate and len(df) <= max_annotations:
        for i, row in df.iterrows():
            plt.text(
                coords_2d[i, 0] + 0.3,
                coords_2d[i, 1] + 0.3,
                row["material"],
                fontsize=8,
                alpha=0.75,
            )

    plt.title(title, fontsize=14)
    plt.xlabel("Dimension 1", fontsize=12)
    plt.ylabel("Dimension 2", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(handles, labels, loc="best", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    svg_path = os.path.splitext(output_path)[0] + ".svg"
    plt.savefig(svg_path, format="svg", bbox_inches="tight")
    plt.close()
    print(f"  ✓ 保存: {output_path}")
    print(f"  ✓ 保存: {svg_path}")


def evaluate_model(
    model_path: str,
    model_name: str,
    df: pd.DataFrame,
    embed_texts: Sequence[str],
    embed_mode: str,
    output_dir: str,
    reduce_method: str,
    batch_size: int,
    annotate: bool,
    max_length: int,
    tokenizer_path: Optional[str] = None,
) -> Dict[str, float]:
    print(f"\n{'='*60}")
    print(f"评估模型: {model_name}  [{embed_mode}]")
    print(f"路径: {model_path}")
    if embed_texts:
        print(f"输入示例: {embed_texts[0][:120]}{'...' if len(embed_texts[0]) > 120 else ''}")
    print("="*60)

    tokenizer, model, device = load_bert_encoder(model_path, tokenizer_path)
    embeddings = encode_texts(
        embed_texts,
        tokenizer,
        model,
        device,
        batch_size=batch_size,
        max_length=max_length,
    )

    metrics = compute_clustering_metrics(embeddings, df["domain"].tolist())
    metrics["embed_mode"] = embed_mode
    print_metrics(f"{model_name} ({embed_mode})", metrics)

    coords = reduce_to_2d(embeddings, method=reduce_method)
    safe_name = re.sub(r"[^\w\-]+", "_", f"{model_name}_{embed_mode}")
    plot_path = os.path.join(output_dir, f"material_embeddings_{safe_name}.png")
    plot_embedding_space(
        coords,
        df,
        title=f"Material Embeddings — {model_name} ({embed_mode})",
        output_path=plot_path,
        annotate=annotate,
    )

    emb_df = df.copy()
    emb_df["embed_text"] = list(embed_texts)
    emb_df[[f"dim_{i}" for i in range(embeddings.shape[1])]] = embeddings
    emb_df[["x", "y"]] = coords
    emb_csv = os.path.join(output_dir, f"embeddings_{safe_name}.csv")
    emb_df.to_csv(emb_csv, index=False)
    print(f"  ✓ 保存: {emb_csv}")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return metrics


def save_metrics_table(all_metrics: Dict[str, Dict[str, float]], output_dir: str) -> None:
    rows = []
    for key, m in all_metrics.items():
        if "|" in key:
            model_label, embed_mode = key.split("|", 1)
        else:
            model_label, embed_mode = key, m.get("embed_mode", "")
        knn = next((v for k, v in m.items() if k.startswith("knn_") and k.endswith("_purity")), None)
        rows.append({
            "model": model_label,
            "embed_mode": embed_mode,
            "n_samples": int(m.get("n_samples", 0)),
            "n_domains": int(m.get("n_domains", 0)),
            "silhouette": m.get("silhouette"),
            "separation_ratio": m.get("separation_ratio"),
            "knn_purity": knn,
            "mean_intra_domain_sim": m.get("mean_intra_domain_sim"),
            "mean_inter_domain_sim": m.get("mean_inter_domain_sim"),
            "davies_bouldin": m.get("davies_bouldin"),
            "nmi_kmeans": m.get("nmi_kmeans"),
            "ari_kmeans": m.get("ari_kmeans"),
        })
    pd.DataFrame(rows).to_csv(os.path.join(output_dir, "cluster_metrics.csv"), index=False)


def resolve_models_to_run(model_names: Optional[str]) -> List[Tuple[str, str, Optional[str]]]:
    """
    从 DEFAULT_MODELS 解析待跑模型。
    返回 [(显示名称, 模型路径, 分词器fallback路径), ...]
    """
    parsed = [_parse_model_entry(e) for e in DEFAULT_MODELS]

    if model_names:
        wanted = {n.strip() for n in model_names.split(",") if n.strip()}
        name_to_entry = {name: (path, tok) for name, path, tok in parsed}
        selected: List[Tuple[str, str, Optional[str]]] = []
        for name in wanted:
            entry = name_to_entry.get(name)
            if entry is None:
                print(f"  ⚠ 未知模型名（未在 DEFAULT_MODELS 中）: {name}")
                continue
            path, tok = entry
            if not os.path.exists(path):
                print(f"  ⚠ 路径不存在，跳过: {name} → {path}")
                continue
            selected.append((name, path, tok))
        return selected

    selected = []
    for name, path, tok in parsed:
        if os.path.exists(path):
            selected.append((name, path, tok))
        else:
            print(f"  ⚠ 路径不存在，跳过: {name} → {path}")
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description="MatBERT 材料嵌入聚类评估")
    parser.add_argument("--csv", default=DEFAULT_CSV_PATH, help="带 domain 标签的 CSV")
    parser.add_argument(
        "--models",
        default=None,
        help="逗号分隔的模型名（见脚本顶部 DEFAULT_MODELS）；默认跑全部已存在的模型",
    )
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="输出目录")
    parser.add_argument("--material-col", default="material", help="材料列名")
    parser.add_argument("--domain-col", default="domain", help="领域列名")
    parser.add_argument("--no-auto-domain", action="store_true", help="禁用自动领域推断")
    parser.add_argument("--reduce", choices=("umap", "tsne"), default="umap", help="降维方法")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--annotate", action="store_true", help="在图上标注材料名")
    parser.add_argument(
        "--embed-mode",
        choices=("auto", "formula", "formula_reason", "formula_domain", "both"),
        default="formula_reason",
        help="嵌入文本模式（默认 formula+reason；both=同时对比两种）",
    )
    parser.add_argument("--max-length", type=int, default=128, help="tokenizer 最大长度")
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        print(f"✗ 找不到 CSV: {args.csv}")
        return 1

    print("\n[模型列表]")
    models_to_run = resolve_models_to_run(args.models)
    if not models_to_run:
        print("✗ 没有可运行的模型，请检查 DEFAULT_MODELS 路径或 --models 参数")
        return 1
    for name, path, tok_fb in models_to_run:
        tok_hint = f" (tokenizer←{tok_fb})" if tok_fb else ""
        print(f"  ✓ {name}: {path}{tok_hint}")

    os.makedirs(args.output_dir, exist_ok=True)

    print("="*60)
    print("MatBERT 材料嵌入聚类评估")
    print("="*60)

    print(f"\n[加载数据] {args.csv}")
    df = load_materials(
        args.csv,
        material_col=args.material_col,
        domain_col=args.domain_col,
        auto_domain=not args.no_auto_domain,
    )
    print_domain_stats(df)

    embed_modes = resolve_embed_modes(df, args.embed_mode)
    print(f"\n[嵌入模式] {', '.join(embed_modes)}")
    if "formula_reason" in embed_modes and "reason" not in df.columns:
        print("  ⚠ CSV 无 reason 列，formula_reason 将回退为 formula+domain")

    annotate = args.annotate or len(df) <= 250
    all_metrics: Dict[str, Dict[str, float]] = {}

    for embed_mode in embed_modes:
        embed_texts = build_embed_texts(df, embed_mode)
        max_len = args.max_length if embed_mode != "formula" else min(args.max_length, 64)

        for model_label, model_path, tokenizer_path in models_to_run:
            key = f"{model_label}|{embed_mode}"
            try:
                all_metrics[key] = evaluate_model(
                    model_path,
                    model_label,
                    df,
                    embed_texts,
                    embed_mode,
                    args.output_dir,
                    args.reduce,
                    args.batch_size,
                    annotate,
                    max_len,
                    tokenizer_path,
                )
            except Exception as e:
                print(f"\n  ✗ 跳过 {model_label} ({embed_mode}): {e}\n")

    # 汇总对比
    if len(all_metrics) > 1:
        print("\n" + "="*72)
        print("模型对比（分离比 / Silhouette / kNN 纯度，越高越好）")
        print("="*72)
        header = f"{'模型':<22} {'模式':<18} {'分离比':>8} {'Silhouette':>12} {'kNN纯度':>10}"
        print(header)
        print("-" * len(header))
        for key, m in all_metrics.items():
            label, mode = key.split("|", 1) if "|" in key else (key, m.get("embed_mode", ""))
            sil = m.get("silhouette", float("nan"))
            knn = next((v for k, v in m.items() if k.startswith("knn_") and k.endswith("_purity")), float("nan"))
            print(f"{label:<22} {mode:<18} {m['separation_ratio']:>8.4f} {sil:>12.4f} {knn:>10.4f}")

    metrics_path = os.path.join(args.output_dir, "cluster_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)
    save_metrics_table(all_metrics, args.output_dir)
    print(f"\n✓ 指标已保存: {metrics_path}")
    print(f"✓ 指标表格: {os.path.join(args.output_dir, 'cluster_metrics.csv')}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
