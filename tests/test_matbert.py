"""
BERT 优势评估任务
设计能体现 BERT 上下文理解能力的任务：

1. 材料-属性匹配：判断材料是否具有某属性
2. 上下文材料推理：根据句子上下文推断材料
3. 材料关系判断：判断两个材料的关系
4. 句子语义相似度：比较材料描述的语义相似性
5. 掩码填充任务：预测句子中被掩盖的材料

这些任务需要理解上下文语义，BERT 应该比传统词向量更有优势
"""

import os
import re
import json
import random
import numpy as np
import pandas as pd
import torch
from gensim.models import Word2Vec, FastText
from transformers import AutoTokenizer, AutoModel, AutoModelForMaskedLM
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ===== 路径配置 =====
# --- 静态词嵌入模型 ---
WORD2VEC_SG_PATH = r"/root/autodl-tmp/model/word2vec-sg/word2vec_sg.model"
WORD2VEC_CBOW_PATH = r"/root/autodl-tmp/model/word2vec-cbow/word2vec_cbow.model"
FASTTEXT_PATH = r"/root/autodl-tmp/model/fasttext/fasttext.model"

# --- BERT 基线模型（未经继续预训练）---
BERT_BASE_PATH = r"/root/autodl-tmp/model/bert-base-cased"
MATSCIBERT_PATH = r"/root/autodl-tmp/model/MatSCIBERT"
MATBERT_BASE_PATH = r"/root/autodl-tmp/model/matbert-base-cased"

# --- 2D 位置编码继续预训练模型 ---
BERT_2D_PATH = r"/root/autodl-tmp/model/bert-2d"
MATBERT_2D_PATH = r"/root/autodl-tmp/model/matbert-2d"
MATSCIBERT_2D_PATH = r"/root/autodl-tmp/model/matscibert-2d"

# --- ESimCSE 对比学习模型 ---
BERT_ESIMCSE_PATH = r"/root/autodl-tmp/model/bert-esimcse"
MATBERT_ESIMCSE_PATH = r"/root/autodl-tmp/model/matbert-esimcse"
MATSCIBERT_ESIMCSE_PATH = r"/root/autodl-tmp/model/matscibert-esimcse"

# --- MATTER 领域感知分词器训练的模型（旧，3 epoch / 原始语料）---
MATBERT_BASED_MATTER_PATH = r"/root/autodl-tmp/code/test/model_matter"

# --- 200万摘要训练的 MATTER 模型（新）---
# trainer.save_model() 直接保存到 MODEL_OUTPUT_DIR，也可改为具体 checkpoint 路径
# 例如：r"/root/autodl-tmp/code/test/model_matter/checkpoint-XXXXX"
MATBERT_MATTER_200W_PATH = r"/root/autodl-tmp/code/test/model_matter/checkpoint-190000"

OUTPUT_DIR = r"/root/autodl-tmp/bert_eval"

# --- 原始语料目录（用于自动生成掩码填充测试数据）---
CORPUS_DIR = r"/root/autodl-tmp/abstract_data/200abts"

# ===== 评估数据配置文件 =====
EVAL_DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_data.json")


def load_eval_data(path=None):
    """
    从 eval_data.json 加载评估数据。
    后续扩充测试数据只需编辑 eval_data.json，无需修改代码。
    """
    if path is None:
        path = EVAL_DATA_PATH

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"评估数据文件不存在: {path}\n"
            f"请确保 eval_data.json 与本脚本在同一目录下。"
        )

    with open(path, 'r', encoding='utf-8') as f:
        raw = json.load(f)

    # 转换为代码所需的 tuple 格式
    # 兼容 "material_property_pairs" 和 "material_property_pairs_extended" 两种键名
    mp_key = "material_property_pairs_extended" if "material_property_pairs_extended" in raw else "material_property_pairs"
    material_property_pairs = [
        (item[0], item[1], item[2])
        for item in raw[mp_key]["data"]
    ]

    context_inference_tasks = [
        (item["description"], item["answer"], item["distractors"])
        for item in raw["context_inference_tasks"]["data"]
    ]

    material_relation_tasks = [
        (item[0], item[1], item[2])
        for item in raw["material_relation_tasks"]["data"]
    ]

    semantic_similarity_pairs = [
        (item[0], item[1], item[2])
        for item in raw["semantic_similarity_pairs"]["data"]
    ]

    mask_fill_tasks = [
        (item[0], item[1])
        for item in raw["mask_fill_tasks"]["data"]
    ]

    print(f"从 {os.path.basename(path)} 加载评估数据:")
    print(f"  材料-属性匹配: {len(material_property_pairs)} 条")
    print(f"  上下文推理:     {len(context_inference_tasks)} 条")
    print(f"  材料关系判断:   {len(material_relation_tasks)} 条")
    print(f"  语义相似度:     {len(semantic_similarity_pairs)} 条")
    print(f"  掩码填充:       {len(mask_fill_tasks)} 条")

    # 读取自动掩码配置（如果存在）
    auto_mask_config = raw.get("auto_mask_config", None)

    return {
        "material_property_pairs": material_property_pairs,
        "context_inference_tasks": context_inference_tasks,
        "material_relation_tasks": material_relation_tasks,
        "semantic_similarity_pairs": semantic_similarity_pairs,
        "mask_fill_tasks": mask_fill_tasks,
        "auto_mask_config": auto_mask_config,
    }


def generate_mask_tasks_from_corpus(corpus_dir, auto_mask_config):
    """
    从原始语料中自动提取包含材料名的句子，将材料名替换为 [MASK]，
    生成掩码填充测试数据。

    流程：
      1. 读取 corpus_dir 下所有 .txt 文件
      2. 按句号/换行拆分为句子
      3. 搜索包含 material_list 中材料名的句子
      4. 将材料名替换为 [MASK]，作为测试样本

    Args:
        corpus_dir: 原始语料目录
        auto_mask_config: eval_data.json 中的 auto_mask_config 配置

    Returns:
        list of (masked_sentence, answer)
    """
    if not auto_mask_config or not auto_mask_config.get("enabled", False):
        return []

    if not os.path.isdir(corpus_dir):
        print(f"  ⚠ 语料目录不存在: {corpus_dir}，跳过自动生成")
        return []

    material_list = auto_mask_config.get("material_list", [])
    max_per_material = auto_mask_config.get("max_samples_per_material", 5)
    max_total = auto_mask_config.get("max_total_samples", 200)
    min_len = auto_mask_config.get("min_sentence_length", 40)
    max_len = auto_mask_config.get("max_sentence_length", 300)
    seed = auto_mask_config.get("seed", 42)

    if not material_list:
        print("  ⚠ 材料名列表为空，跳过自动生成")
        return []

    # 按长度降序排列材料名，优先匹配长名称（如 "LiFePO4" 优先于 "Fe"）
    material_list_sorted = sorted(material_list, key=len, reverse=True)

    # 构建正则：匹配完整的材料名（单词边界）
    # 对于化学式如 MoS2, LiFePO4，使用 \b 不太可靠，改用前后非字母数字判断
    patterns = {}
    for mat in material_list_sorted:
        # 转义特殊字符
        escaped = re.escape(mat)
        # 使用 lookaround 确保前后不是字母或数字（避免子串匹配）
        pat = re.compile(r'(?<![a-zA-Z0-9])' + escaped + r'(?![a-zA-Z0-9])', re.IGNORECASE)
        patterns[mat] = pat

    # 采样上限：不需要扫描全部句子
    max_sentences_to_scan = auto_mask_config.get("max_sentences_to_scan", 100000)

    # 合并所有材料名为一个大正则，用于快速筛选（一次 search 判定命中）
    combined_pattern = re.compile(
        r'(?<![a-zA-Z0-9])(?:' +
        '|'.join(re.escape(m) for m in material_list_sorted) +
        r')(?![a-zA-Z0-9])',
        re.IGNORECASE
    )

    print(f"  从语料自动生成掩码任务 (材料数: {len(material_list)}) ...")

    # 收集所有句子
    sentences = []
    txt_files = sorted([f for f in os.listdir(corpus_dir) if f.endswith('.txt')])
    for fname in txt_files:
        fpath = os.path.join(corpus_dir, fname)
        try:
            with open(fpath, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    for sent in re.split(r'(?<=[.!?])\s+', line):
                        sent = sent.strip()
                        if min_len <= len(sent) <= max_len:
                            sentences.append(sent)
        except Exception:
            continue

    print(f"  语料句子总数: {len(sentences):,}")

    # 采样：不需要扫描全部句子
    rng = random.Random(seed)
    if len(sentences) > max_sentences_to_scan:
        rng.shuffle(sentences)
        sentences = sentences[:max_sentences_to_scan]
        print(f"  随机采样 {max_sentences_to_scan:,} 条句子进行匹配")

    # 快速筛选：合并正则一次判定
    candidates_per_material = {mat: [] for mat in material_list_sorted}
    hit_count = 0

    for sent in sentences:
        match = combined_pattern.search(sent)
        if not match:
            continue
        for mat in material_list_sorted:
            if patterns[mat].search(sent):
                if len(candidates_per_material[mat]) < max_per_material:
                    candidates_per_material[mat].append(sent)
                hit_count += 1
                break

    print(f"  命中句子: {hit_count:,}")

    # 生成掩码任务
    generated = []
    for mat in material_list_sorted:
        cands = candidates_per_material[mat]
        if not cands:
            continue
        rng.shuffle(cands)
        for sent in cands:
            masked = patterns[mat].sub("[MASK]", sent, count=1)
            if masked != sent:
                generated.append((masked, mat))

    if len(generated) > max_total:
        rng.shuffle(generated)
        generated = generated[:max_total]

    print(f"  自动生成掩码任务: {len(generated)} 条")

    # 统计每个材料的样本数
    mat_counts = {}
    for _, mat in generated:
        mat_counts[mat] = mat_counts.get(mat, 0) + 1
    top_materials = sorted(mat_counts.items(), key=lambda x: x[1], reverse=True)[:10]
    print(f"  Top材料分布: {dict(top_materials)}")

    return generated


# ===== 模型加载 =====

def load_word2vec(path, name):
    try:
        model = Word2Vec.load(path)
        print(f"✓ 加载 {name}")
        return model, "word2vec"
    except:
        return None, None

def load_fasttext(path, name):
    try:
        model = FastText.load(path)
        print(f"✓ 加载 {name}")
        return model, "fasttext"
    except:
        return None, None

def _load_tokenizer_safe(path):
    """
    安全加载分词器，兼容使用自定义词表（如 MATTER 分词器）的模型。
    AutoTokenizer 可能因 tokenizer_config.json 缺失而失败，
    此时回退到 BertTokenizer 直接读取 vocab.txt。
    """
    try:
        return AutoTokenizer.from_pretrained(path)
    except Exception:
        from transformers import BertTokenizer
        return BertTokenizer.from_pretrained(path)


def load_bert_model(path, name):
    try:
        tokenizer = _load_tokenizer_safe(path)
        model = AutoModel.from_pretrained(path)
        model.eval()
        if torch.cuda.is_available():
            model = model.cuda()
        print(f"✓ 加载 {name}")
        return (tokenizer, model), "bert"
    except Exception as e:
        print(f"✗ 加载失败 {name}: {e}")
        return None, None

def load_bert_mlm(path, name):
    """加载用于掩码填充的 BERT 模型"""
    try:
        tokenizer = _load_tokenizer_safe(path)
        model = AutoModelForMaskedLM.from_pretrained(path)
        model.eval()
        if torch.cuda.is_available():
            model = model.cuda()
        print(f"✓ 加载 MLM {name}")
        return (tokenizer, model), "bert_mlm"
    except Exception as e:
        print(f"✗ 加载 MLM 失败 {name}: {e}")
        return None, None


# ===== 嵌入函数 =====

def get_word2vec_embedding(text, model):
    tokens = text.lower().replace("-", " ").split()
    vectors = []
    for tok in tokens:
        if tok in model.wv:
            vectors.append(model.wv[tok])
    if not vectors:
        return None
    return np.mean(vectors, axis=0)

def get_bert_embedding(text, tokenizer, model):
    """使用 mean pooling 获取 BERT 句子嵌入"""
    inputs = tokenizer(text, return_tensors="pt", max_length=128, 
                       truncation=True, padding=True)
    if torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Mean pooling
    attention_mask = inputs['attention_mask']
    token_embeddings = outputs.last_hidden_state
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
    sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    return (sum_embeddings / sum_mask).cpu().numpy()[0]

def get_embedding(text, model, model_type):
    if model_type in ["word2vec", "fasttext"]:
        return get_word2vec_embedding(text, model)
    elif model_type == "bert":
        tokenizer, bert_model = model
        return get_bert_embedding(text, tokenizer, bert_model)
    return None

def cosine_similarity(a, b):
    if a is None or b is None:
        return 0
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)


def _clean_decoded_token(token_str: str) -> str:
    """
    清理解码后的 token 字符串，处理子词前缀：
      - WordPiece:    "##phene" → "phene"
      - BPE/RoBERTa:  "Ġgraphene" → "graphene"
      - SentencePiece: "▁graphene" → "graphene"
    """
    token_str = token_str.strip().lower()
    if token_str.startswith("##"):
        token_str = token_str[2:]
    if token_str.startswith("Ġ") or token_str.startswith("ġ"):
        token_str = token_str[1:]
    if token_str.startswith("▁"):
        token_str = token_str[1:]
    return token_str


# ===== 任务 1: 材料-属性匹配评估（检索式）=====

def evaluate_property_matching(model, model_type, model_name, data):
    """
    评估材料-属性匹配任务（检索式）。

    评估逻辑：
      以属性描述作为查询（query），从数据集中所有唯一材料构成的候选集中，
      通过余弦相似度排序，找出最匹配的材料。对于每个正样本
      (material, property, label=1)，检查正确材料是否排在候选集首位。

    指标：
      - Accuracy@1：正确材料排第 1 的比例
      - Accuracy@3：正确材料在前 3 的比例
      - MRR：平均倒数排名（Mean Reciprocal Rank）
    """
    print(f"\n{'='*60}")
    print(f"任务1 - 材料属性匹配（检索式）: {model_name}")
    print('='*60)

    # 收集所有唯一材料，构建候选集
    all_materials = list({material for material, _, _ in data})
    all_materials.sort()

    # 预先计算所有候选材料的嵌入
    mat_embeddings = {}
    for mat in all_materials:
        emb = get_embedding(mat, model, model_type)
        if emb is not None:
            mat_embeddings[mat] = emb

    valid_candidates = list(mat_embeddings.keys())
    if not valid_candidates:
        print("  ⚠ 无法获取任何材料嵌入，跳过")
        return None

    # 仅对正样本做检索评估
    positive_pairs = [(mat, prop) for mat, prop, label in data if label == 1]
    if not positive_pairs:
        print("  ⚠ 无正样本，跳过")
        return None

    hit1 = 0
    hit3 = 0
    mrr = 0.0
    total = 0
    skipped = 0

    for correct_mat, property_desc in positive_pairs:
        if correct_mat not in mat_embeddings:
            skipped += 1
            continue

        prop_emb = get_embedding(property_desc, model, model_type)
        if prop_emb is None:
            skipped += 1
            continue

        # 计算属性描述与所有候选材料的相似度
        scores = {
            mat: cosine_similarity(prop_emb, mat_embeddings[mat])
            for mat in valid_candidates
        }

        # 按相似度降序排列
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        ranked_mats = [m for m, _ in ranked]

        # 计算指标
        try:
            rank = ranked_mats.index(correct_mat) + 1  # 1-based
        except ValueError:
            skipped += 1
            continue

        if rank == 1:
            hit1 += 1
        if rank <= 3:
            hit3 += 1
        mrr += 1.0 / rank
        total += 1

        # 打印详情
        top3_str = ", ".join(ranked_mats[:3])
        mark = "✓" if rank == 1 else f"#{rank}"
        print(f"  [{mark}] 属性: \"{property_desc}\" | 正确: {correct_mat} | Top3: [{top3_str}]")

    if total == 0:
        print("  ⚠ 没有可评估的样本")
        return None

    acc1 = hit1 / total
    acc3 = hit3 / total
    mrr_score = mrr / total

    print(f"\n  候选材料数:   {len(valid_candidates)}")
    print(f"  评估样本数:   {total}（跳过 {skipped} 条）")
    print(f"  Accuracy@1:  {acc1:.3f} ({hit1}/{total})")
    print(f"  Accuracy@3:  {acc3:.3f} ({hit3}/{total})")
    print(f"  MRR:         {mrr_score:.3f}")

    return {
        "accuracy": acc1,
        "acc_top3": acc3,
        "mrr": mrr_score,
        "total": total,
        "num_candidates": len(valid_candidates),
    }


# ===== 任务 2: 上下文材料推理评估 =====

def evaluate_context_inference(model, model_type, model_name, data):
    """评估上下文推理任务"""
    print(f"\n{'='*60}")
    print(f"任务2 - 上下文材料推理: {model_name}")
    print('='*60)
    
    correct = 0
    total = 0
    mrr = 0
    
    for description, correct_material, distractors in data:
        candidates = [correct_material] + distractors
        
        # 获取描述句子的嵌入
        desc_emb = get_embedding(description, model, model_type)
        if desc_emb is None:
            continue
        
        # 计算与每个候选材料的相似度
        scores = []
        for cand in candidates:
            cand_emb = get_embedding(cand, model, model_type)
            if cand_emb is None:
                scores.append(-1)
            else:
                scores.append(cosine_similarity(desc_emb, cand_emb))
        
        # 排序
        sorted_idx = np.argsort(scores)[::-1]
        predicted_material = candidates[sorted_idx[0]]
        
        # 计算指标
        if predicted_material.lower() == correct_material.lower():
            correct += 1
        
        # MRR
        for rank, idx in enumerate(sorted_idx):
            if candidates[idx].lower() == correct_material.lower():
                mrr += 1.0 / (rank + 1)
                break
        
        total += 1
        
        # 打印结果
        mark = "✓" if predicted_material.lower() == correct_material.lower() else "✗"
        print(f"  {mark} 正确: {correct_material}, 预测: {predicted_material}")
    
    if total == 0:
        return None
    
    acc = correct / total
    mrr = mrr / total
    
    print(f"\n  准确率: {acc:.3f} ({correct}/{total})")
    print(f"  MRR: {mrr:.3f}")
    
    return {"accuracy": acc, "mrr": mrr, "correct": correct, "total": total}


# ===== 任务 3: 句子语义相似度评估 =====

def evaluate_semantic_similarity(model, model_type, model_name, data):
    """评估句子语义相似度任务"""
    print(f"\n{'='*60}")
    print(f"任务3 - 句子语义相似度: {model_name}")
    print('='*60)
    
    predictions = []
    labels = []
    similarities = []
    
    for sent1, sent2, label in data:
        emb1 = get_embedding(sent1, model, model_type)
        emb2 = get_embedding(sent2, model, model_type)
        
        if emb1 is None or emb2 is None:
            continue
        
        sim = cosine_similarity(emb1, emb2)
        similarities.append(sim)
        
        # 阈值分类
        pred = 1 if sim > 0.7 else 0
        predictions.append(pred)
        labels.append(label)
    
    if len(predictions) == 0:
        return None
    
    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions)
    
    # 计算相似/不相似句子对的平均相似度差
    pos_sims = [s for s, l in zip(similarities, labels) if l == 1]
    neg_sims = [s for s, l in zip(similarities, labels) if l == 0]
    
    avg_pos = np.mean(pos_sims) if pos_sims else 0
    avg_neg = np.mean(neg_sims) if neg_sims else 0
    separation = avg_pos - avg_neg
    
    print(f"  准确率: {acc:.3f}")
    print(f"  F1 分数: {f1:.3f}")
    print(f"  相似对平均相似度: {avg_pos:.3f}")
    print(f"  不相似对平均相似度: {avg_neg:.3f}")
    print(f"  分离度 (差值): {separation:.3f}")
    
    return {
        "accuracy": acc, 
        "f1": f1, 
        "avg_pos_sim": avg_pos,
        "avg_neg_sim": avg_neg,
        "separation": separation
    }


# ===== 任务 4: 掩码填充评估 (仅 BERT) =====

def evaluate_mask_filling(tokenizer, model, model_name, data):
    """评估掩码填充任务"""
    print(f"\n{'='*60}")
    print(f"任务4 - 掩码填充 (MLM): {model_name}")
    print('='*60)
    
    correct = 0
    total = 0
    top5_correct = 0
    
    for sentence, answer in data:
        inputs = tokenizer(sentence, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        
        # 找到 [MASK] 的位置
        mask_token_id = tokenizer.mask_token_id
        mask_idx = (inputs['input_ids'] == mask_token_id).nonzero(as_tuple=True)[1]
        
        if len(mask_idx) == 0:
            continue
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
        
        # 获取 [MASK] 位置的预测
        mask_logits = logits[0, mask_idx[0], :]
        top_tokens = torch.topk(mask_logits, 10).indices.tolist()
        predicted_raw = [tokenizer.decode([t]).strip() for t in top_tokens]
        predicted_clean = [_clean_decoded_token(t) for t in predicted_raw]
        
        answer_lower = answer.lower()
        
        def _match(pred, ans):
            return pred == ans or ans in pred or pred in ans
        
        # Top-1 准确率
        if _match(predicted_clean[0], answer_lower):
            correct += 1
        
        # Top-5 准确率
        if any(_match(w, answer_lower) for w in predicted_clean[:5]):
            top5_correct += 1
        
        total += 1
        
        # 打印结果（同时显示原始和清理后的预测）
        mark = "✓" if _match(predicted_clean[0], answer_lower) else "✗"
        print(f"  {mark} 正确: {answer}, Top5预测: {predicted_clean[:5]} (原始: {predicted_raw[:5]})")
    
    if total == 0:
        return None
    
    acc = correct / total
    acc_top5 = top5_correct / total
    
    print(f"\n  Top-1 准确率: {acc:.3f} ({correct}/{total})")
    print(f"  Top-5 准确率: {acc_top5:.3f} ({top5_correct}/{total})")
    
    return {"top1_accuracy": acc, "top5_accuracy": acc_top5}


# ===== 主函数 =====

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("="*60)
    print("BERT 优势评估任务")
    print("="*60)
    
    # 加载评估数据
    print("\n[加载评估数据]")
    eval_data = load_eval_data()

    # 从语料自动生成掩码填充任务，与手动数据合并
    auto_mask_config = eval_data.get("auto_mask_config")
    if auto_mask_config and auto_mask_config.get("enabled", False):
        auto_mask_tasks = generate_mask_tasks_from_corpus(CORPUS_DIR, auto_mask_config)
        if auto_mask_tasks:
            manual_count = len(eval_data["mask_fill_tasks"])
            eval_data["mask_fill_tasks"] = eval_data["mask_fill_tasks"] + auto_mask_tasks
            print(f"  掩码填充合计: {len(eval_data['mask_fill_tasks'])} 条 "
                  f"(手动 {manual_count} + 自动 {len(auto_mask_tasks)})")
    
    # 加载模型
    models = {}
    
    print("\n[加载模型]")
    
    if os.path.exists(WORD2VEC_SG_PATH):
        m, t = load_word2vec(WORD2VEC_SG_PATH, "Word2Vec-SG")
        if m: models["Word2Vec-SG"] = (m, t)
    
    if os.path.exists(WORD2VEC_CBOW_PATH):
        m, t = load_word2vec(WORD2VEC_CBOW_PATH, "Word2Vec-CBOW")
        if m: models["Word2Vec-CBOW"] = (m, t)
    
    if os.path.exists(FASTTEXT_PATH):
        m, t = load_fasttext(FASTTEXT_PATH, "FastText")
        if m: models["FastText"] = (m, t)
    
    if os.path.exists(BERT_BASE_PATH):
        m, t = load_bert_model(BERT_BASE_PATH, "BERT-base")
        if m: models["BERT-base"] = (m, t)
    
    if os.path.exists(MATSCIBERT_PATH):
        m, t = load_bert_model(MATSCIBERT_PATH, "MatSciBERT")
        if m: models["MatSciBERT"] = (m, t)
    
    if os.path.exists(MATBERT_BASE_PATH):
        m, t = load_bert_model(MATBERT_BASE_PATH, "MatBERT-base")
        if m: models["MatBERT-base"] = (m, t)
    
    if os.path.exists(BERT_2D_PATH):
        m, t = load_bert_model(BERT_2D_PATH, "BERT-2D")
        if m: models["BERT-2D"] = (m, t)
    
    if os.path.exists(MATBERT_2D_PATH):
        m, t = load_bert_model(MATBERT_2D_PATH, "MatBERT-2D")
        if m: models["MatBERT-2D"] = (m, t)
    
    if os.path.exists(MATSCIBERT_2D_PATH):
        m, t = load_bert_model(MATSCIBERT_2D_PATH, "MatSciBERT-2D")
        if m: models["MatSciBERT-2D"] = (m, t)
    
    # ESimCSE 模型
    if os.path.exists(MATBERT_ESIMCSE_PATH):
        m, t = load_bert_model(MATBERT_ESIMCSE_PATH, "MatBERT-ESimCSE")
        if m: models["MatBERT-ESimCSE"] = (m, t)

    if os.path.exists(BERT_ESIMCSE_PATH):
        m, t = load_bert_model(BERT_ESIMCSE_PATH, "BERT-ESimCSE")
        if m: models["BERT-ESimCSE"] = (m, t)

    if os.path.exists(MATSCIBERT_ESIMCSE_PATH):
        m, t = load_bert_model(MATSCIBERT_ESIMCSE_PATH, "MatSciBERT-ESimCSE")
        if m: models["MatSciBERT-ESimCSE"] = (m, t)

    # MATTER 领域感知分词器训练的模型（旧，3 epoch / 原始语料）
    if os.path.exists(MATBERT_BASED_MATTER_PATH):
        m, t = load_bert_model(MATBERT_BASED_MATTER_PATH, "MatBERT-MATTER")
        if m: models["MatBERT-MATTER"] = (m, t)
    else:
        print(f"⚠ MatBERT-MATTER 路径不存在，已跳过: {MATBERT_BASED_MATTER_PATH}")

    # MATTER 领域感知分词器 + 200万摘要继续预训练（新）
    if os.path.exists(MATBERT_MATTER_200W_PATH):
        m, t = load_bert_model(MATBERT_MATTER_200W_PATH, "MatBERT-MATTER-200W")
        if m: models["MatBERT-MATTER-200W"] = (m, t)
    else:
        print(f"⚠ MatBERT-MATTER-200W 路径不存在，已跳过: {MATBERT_MATTER_200W_PATH}")
    
    print(f"\n共加载 {len(models)} 个模型")
    
    # 评估所有模型
    all_results = {}
    
    for name, (model, model_type) in models.items():
        model_results = {}
        
        # 任务 1: 材料-属性匹配
        r1 = evaluate_property_matching(model, model_type, name, eval_data["material_property_pairs"])
        if r1: model_results["property_matching"] = r1
        
        # 任务 2: 上下文材料推理
        r2 = evaluate_context_inference(model, model_type, name, eval_data["context_inference_tasks"])
        if r2: model_results["context_inference"] = r2
        
        # 任务 3: 句子语义相似度
        r3 = evaluate_semantic_similarity(model, model_type, name, eval_data["semantic_similarity_pairs"])
        if r3: model_results["semantic_similarity"] = r3
        
        all_results[name] = model_results
    
    # 任务 4: 掩码填充 (仅 BERT 模型)
    print("\n" + "="*60)
    print("掩码填充任务 (仅 BERT 模型)")
    print("="*60)
    
    mlm_results = {}
    bert_paths = [
        (BERT_BASE_PATH, "BERT-base"),
        (MATBERT_BASE_PATH, "MatBERT-base"),
        (MATSCIBERT_PATH, "MatSciBERT"),
        (BERT_2D_PATH, "BERT-2D"),
        (MATBERT_2D_PATH, "MatBERT-2D"),
        (MATSCIBERT_2D_PATH, "MatSciBERT-2D"),
        (MATBERT_BASED_MATTER_PATH, "MatBERT-MATTER"),       # MATTER 分词器模型（旧）
        (MATBERT_MATTER_200W_PATH,  "MatBERT-MATTER-200W"),  # 200万摘要训练（新）
    ]
    
    for path, name in bert_paths:
        if os.path.exists(path):
            mlm_model = load_bert_mlm(path, name)
            if mlm_model[0]:
                tokenizer, model = mlm_model[0]
                r4 = evaluate_mask_filling(tokenizer, model, name, eval_data["mask_fill_tasks"])
                if r4:
                    mlm_results[name] = r4
                    if name in all_results:
                        all_results[name]["mask_filling"] = r4
    
    # 汇总输出
    print("\n" + "="*80)
    print("评估汇总")
    print("="*80)
    
    # 打印表格
    print("\n[任务1: 材料-属性匹配（检索式）]")
    print(f"{'模型':<20} {'Acc@1':<10} {'Acc@3':<10} {'MRR':<10} {'候选数':<8}")
    print("-"*58)
    for name in all_results:
        if "property_matching" in all_results[name]:
            r = all_results[name]["property_matching"]
            acc3_val = r.get('acc_top3', 0)
            mrr_val  = r.get('mrr', 0)
            ncand    = r.get('num_candidates', 0)
            print(f"{name:<20} {r['accuracy']:<10.3f} {acc3_val:<10.3f} {mrr_val:<10.3f} {ncand:<8}")
    
    print("\n[任务2: 上下文材料推理]")
    print(f"{'模型':<20} {'准确率':<10} {'MRR':<10}")
    print("-"*40)
    for name in all_results:
        if "context_inference" in all_results[name]:
            r = all_results[name]["context_inference"]
            print(f"{name:<20} {r['accuracy']:<10.3f} {r['mrr']:<10.3f}")
    
    print("\n[任务3: 句子语义相似度]")
    print(f"{'模型':<20} {'准确率':<10} {'分离度':<10}")
    print("-"*40)
    for name in all_results:
        if "semantic_similarity" in all_results[name]:
            r = all_results[name]["semantic_similarity"]
            print(f"{name:<20} {r['accuracy']:<10.3f} {r['separation']:<10.3f}")
    
    print("\n[任务4: 掩码填充 (仅BERT)]")
    print(f"{'模型':<20} {'Top-1准确率':<12} {'Top-5准确率':<12}")
    print("-"*44)
    for name in mlm_results:
        r = mlm_results[name]
        print(f"{name:<20} {r['top1_accuracy']:<12.3f} {r['top5_accuracy']:<12.3f}")
    
    # 保存结果
    save_results(all_results, mlm_results, OUTPUT_DIR)
    
    # 绘图
    plot_results(all_results, mlm_results, OUTPUT_DIR)


def save_results(all_results, mlm_results, output_dir):
    """保存结果到 CSV"""
    rows = []
    for name in all_results:
        row = {"Model": name}
        for task, metrics in all_results[name].items():
            for k, v in metrics.items():
                row[f"{task}_{k}"] = v
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, "bert_eval_results.csv"), index=False)
    print(f"\n✓ 结果已保存到: {output_dir}")


def plot_results(all_results, mlm_results, output_dir):
    """绘制对比图"""
    
    # 提取数据
    models = list(all_results.keys())
    
    # 任务2准确率 (最能体现 BERT 优势)
    task2_acc = []
    for m in models:
        if "context_inference" in all_results[m]:
            task2_acc.append(all_results[m]["context_inference"]["accuracy"])
        else:
            task2_acc.append(0)
    
    # 任务3分离度
    task3_sep = []
    for m in models:
        if "semantic_similarity" in all_results[m]:
            task3_sep.append(all_results[m]["semantic_similarity"]["separation"])
        else:
            task3_sep.append(0)
    
    # 绘图
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 按任务2准确率排序
    sorted_idx = np.argsort(task2_acc)[::-1]
    sorted_models = [models[i] for i in sorted_idx]
    sorted_acc = [task2_acc[i] for i in sorted_idx]
    sorted_sep = [task3_sep[i] for i in sorted_idx]
    
    # 颜色
    colors = ['#3498db' if 'BERT' in m or 'Mat' in m else '#95a5a6' for m in sorted_models]
    
    # 左图: 上下文推理准确率
    bars1 = axes[0].bar(sorted_models, sorted_acc, color=colors)
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].set_title('Context-based Material Inference', fontsize=14)
    axes[0].set_xticklabels(sorted_models, rotation=45, ha='right', fontsize=9)
    axes[0].set_ylim(0, 1.0)
    axes[0].grid(axis='y', alpha=0.3)
    
    for bar, val in zip(bars1, sorted_acc):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{val:.2f}', ha='center', fontsize=9)
    
    # 右图: 语义分离度
    bars2 = axes[1].bar(sorted_models, sorted_sep, color=colors)
    axes[1].set_ylabel('Separation Score', fontsize=12)
    axes[1].set_title('Semantic Similarity Separation', fontsize=14)
    axes[1].set_xticklabels(sorted_models, rotation=45, ha='right', fontsize=9)
    axes[1].grid(axis='y', alpha=0.3)
    
    for bar, val in zip(bars2, sorted_sep):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.2f}', ha='center', fontsize=9)
    
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#3498db', label='BERT-based'),
        Patch(facecolor='#95a5a6', label='Traditional')
    ]
    axes[0].legend(handles=legend_elements, loc='upper right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "bert_advantage_comparison.png"), dpi=150)
    plt.close()
    print(f"✓ 保存: bert_advantage_comparison.png")


if __name__ == "__main__":
    main()
