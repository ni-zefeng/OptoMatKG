"""
MatDetector（BertForTokenClassification）封装：从文本中抽取材料名 / 化学式。

模型目录默认：环境变量 MATDETECTOR_PATH，或 D:/模型/matdetector
分词器：MATBERT_TOKENIZER_PATH，或 HuggingFace alan-yahya/MatBERT（需联网首次下载）
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import List, Optional, Sequence, Tuple

LABEL_MAP = {
    0: "O",
    1: "B-matname",
    2: "I-matname",
    3: "B-mf",
    4: "I-mf",
}

DEFAULT_MATDETECTOR_PATH = r"D:\模型\matdetector"
DEFAULT_TOKENIZER_CANDIDATES = (
    os.getenv("MATBERT_TOKENIZER_PATH", ""),
    DEFAULT_MATDETECTOR_PATH,
    "alan-yahya/MatBERT",
)

# 模型按 README 训练为「逐词」输入；整句 BIO 易误标（如 low、UNK）
_FORMULA_RE = re.compile(r"\b((?:[A-Z][a-z]?\d*){2,8})\b")
_WORD_SPLIT_RE = re.compile(r"[\s,;，。；、\(\)（）\[\]<>]+")
_MATDETECTOR_STOP = frozenset(
    {
        "low", "high", "dark", "and", "the", "with", "at", "on", "of", "thin", "films", "film",
        "glass", "substrate", "nm", "specific", "detectivity", "current", "response",
        "time", "jones", "photodetector", "detector", "working", "need", "一种", "d*",
    }
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_KNOWN_MATERIAL_WORDS = frozenset(
    {
        "graphene", "silicon", "perovskite", "glass", "gaas", "ingaas", "gan",
        "zno", "sno2", "tio2", "mos2", "mxene", "phosphorene", "borophene",
    }
)


@dataclass
class MatDetectorEntities:
    material_names: List[str] = field(default_factory=list)
    material_formulas: List[str] = field(default_factory=list)

    def all_material_terms(self) -> List[str]:
        seen: set[str] = set()
        out: List[str] = []
        for t in self.material_names + self.material_formulas:
            t = (t or "").strip()
            if t and t.lower() not in seen:
                seen.add(t.lower())
                out.append(t)
        return out

    def as_keywords_csv(self) -> str:
        return ",".join(self.all_material_terms())


def default_matdetector_path() -> str:
    return os.getenv("MATDETECTOR_PATH", DEFAULT_MATDETECTOR_PATH)


def matdetector_available(path: Optional[str] = None) -> bool:
    p = path or default_matdetector_path()
    return os.path.isdir(p) and os.path.isfile(os.path.join(p, "config.json"))


def _resolve_tokenizer_path() -> str:
    for cand in DEFAULT_TOKENIZER_CANDIDATES:
        if not cand:
            continue
        if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "vocab.txt")):
            return cand
        if "/" in cand or "\\" not in cand:
            return cand
    return "alan-yahya/MatBERT"


def _spans_from_bio(tokens: Sequence[str], labels: Sequence[str]) -> List[Tuple[str, str]]:
    """合并 B-/I- 标签为 (type, text) 片段。type: matname | mf"""
    spans: List[Tuple[str, str]] = []
    cur_type: Optional[str] = None
    cur_parts: List[str] = []

    def flush() -> None:
        nonlocal cur_type, cur_parts
        if cur_type and cur_parts:
            spans.append((cur_type, "".join(cur_parts)))
        cur_type = None
        cur_parts = []

    for tok, lab in zip(tokens, labels):
        if tok in ("[CLS]", "[SEP]") or tok == "[PAD]":
            continue
        if tok.startswith("##"):
            piece = tok[2:]
            if cur_type:
                cur_parts.append(piece)
            continue
        flush()
        if lab == "O":
            continue
        if lab.startswith("B-"):
            cur_type = lab[2:]
            cur_parts = [tok]
        elif lab.startswith("I-") and cur_type == lab[2:]:
            cur_parts.append(tok)
        else:
            cur_type = lab[2:] if "-" in lab else lab
            cur_parts = [tok]
    flush()
    return spans


def _is_valid_term(term: str) -> bool:
    t = (term or "").strip()
    if len(t) < 2 or len(t) > 32:
        return False
    low = t.lower()
    if "redacted" in low or low.startswith("["):
        return False
    if low in _MATDETECTOR_STOP:
        return False
    if t.isdigit():
        return False
    return True


def _is_valid_material_term(term: str, kind: str) -> bool:
    """过滤指标单位、中文长串、D* 等非材料 token。"""
    if not _is_valid_term(term):
        return False
    if _CJK_RE.search(term):
        return False
    if re.search(r"[*^]|x10|10\^", term, re.IGNORECASE):
        return False
    if re.fullmatch(r"D\*?", term, re.IGNORECASE):
        return False
    if re.fullmatch(r"\d+([x×]10\^?\d+)?", term, re.IGNORECASE):
        return False
    if re.fullmatch(r"\d+\s*(ps|nm|na|k|jones)\b", term, re.IGNORECASE):
        return False
    if re.fullmatch(r"\d+(ps|nm|na|k)\b", term, re.IGNORECASE):
        return False

    low = term.lower()
    if kind == "matname":
        if low in _MATDETECTOR_STOP:
            return False
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9\-]{0,22}", term):
            return True
        return low in _KNOWN_MATERIAL_WORDS

    # mf：须像化学式（含元素+数字）或在已知词表内
    if low in _KNOWN_MATERIAL_WORDS and re.search(r"\d", term):
        return True
    if re.search(r"\d", term) and re.fullmatch(r"[A-Za-z0-9\.]+", term):
        return len(term) <= 12
    return False


def _regex_material_terms(text: str) -> Tuple[List[str], List[str]]:
    """化学式（含数字）与词表/文本中的常见材料英文名。"""
    formulas: List[str] = []
    names: List[str] = []
    src = text or ""
    for m in _FORMULA_RE.finditer(src):
        w = m.group(1)
        if _is_valid_material_term(w, "mf"):
            formulas.append(w)
    for known in _KNOWN_MATERIAL_WORDS:
        for m in re.finditer(rf"\b{re.escape(known)}\b", src, flags=re.IGNORECASE):
            w = m.group(0)
            if _is_valid_material_term(w, "mf"):
                formulas.append(w)
            elif _is_valid_material_term(w, "matname"):
                names.append(w)
    return names, formulas


def _merge_entity_lists(
    names: List[str], formulas: List[str]
) -> MatDetectorEntities:
    seen: set[str] = set()
    out_n: List[str] = []
    out_f: List[str] = []
    for t in names:
        k = t.lower()
        if _is_valid_material_term(t, "matname") and k not in seen:
            seen.add(k)
            out_n.append(t)
    for t in formulas:
        k = t.lower()
        if _is_valid_material_term(t, "mf") and k not in seen:
            seen.add(k)
            out_f.append(t)
    return MatDetectorEntities(material_names=out_n, material_formulas=out_f)


class MatDetectorService:
    def __init__(
        self,
        model_path: Optional[str] = None,
        tokenizer_path: Optional[str] = None,
        device: Optional[str] = None,
        use_fp16: bool = True,
    ):
        self.model_path = model_path or default_matdetector_path()
        self.tokenizer_path = tokenizer_path or _resolve_tokenizer_path()
        self.device = device
        self.use_fp16 = use_fp16
        self._tokenizer = None
        self._model = None
        self._device = None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch

        try:
            from transformers.models.bert.modeling_bert import BertForTokenClassification
            from transformers.models.bert.tokenization_bert import BertTokenizer
        except ModuleNotFoundError as e:
            raise RuntimeError(
                "transformers 与 torch 版本不兼容（常见于 transformers>=4.46 配 torch 2.4）。"
                "请在 matllm 环境中执行: pip install \"transformers>=4.30,<=4.44.2\""
            ) from e

        if not matdetector_available(self.model_path):
            raise FileNotFoundError(
                f"MatDetector 目录无效: {self.model_path}（设置 MATDETECTOR_PATH）"
            )

        self._tokenizer = BertTokenizer.from_pretrained(
            self.tokenizer_path, do_lower_case=False
        )
        model = BertForTokenClassification.from_pretrained(self.model_path)
        if self.use_fp16 and torch.cuda.is_available():
            model = model.half()
        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._device = torch.device(dev)
        model.to(self._device)
        model.eval()
        self._model = model

    def _classify_single_word(self, word: str) -> Optional[str]:
        """官方推荐：一词一行。返回 matname | mf | None。"""
        import torch
        import torch.nn.functional as F

        assert self._tokenizer is not None and self._model is not None
        w = (word or "").strip()
        if not _is_valid_term(w):
            return None

        tokenized = self._tokenizer(
            w, return_tensors="pt", truncation=True, max_length=128
        )
        input_ids = tokenized["input_ids"].to(self._device)
        attention_mask = tokenized["attention_mask"].to(self._device)
        with torch.no_grad():
            logits = self._model(input_ids=input_ids, attention_mask=attention_mask).logits
        probs = F.softmax(logits, dim=2)[0]
        tokens = self._tokenizer.convert_ids_to_tokens(input_ids[0].cpu().tolist())

        label_counts: dict[str, int] = {}
        for tok, prob in zip(tokens, probs):
            if tok in ("[CLS]", "[SEP]") or "redacted" in tok.lower():
                continue
            lid = int(prob.argmax().item())
            lab = LABEL_MAP.get(lid, "O")
            if lab != "O":
                label_counts[lab] = label_counts.get(lab, 0) + 1
        if not label_counts:
            return None
        final = max(label_counts, key=label_counts.get)
        if final in ("B-matname", "I-matname"):
            return "matname"
        if final in ("B-mf", "I-mf"):
            return "mf"
        return None

    def _extract_by_words(self, text: str) -> MatDetectorEntities:
        names: List[str] = []
        formulas: List[str] = []
        seen_words: set[str] = set()
        for raw in _WORD_SPLIT_RE.split(text or ""):
            word = raw.strip(".,;:!?\"'")
            key = word.lower()
            if not word or key in seen_words:
                continue
            if _CJK_RE.search(word) and len(word) > 4:
                continue
            seen_words.add(key)
            kind = self._classify_single_word(word)
            if kind == "matname":
                names.append(word)
            elif kind == "mf":
                formulas.append(word)
        return MatDetectorEntities(material_names=names, material_formulas=formulas)

    def extract_entities(self, text: str, max_length: int = 512) -> MatDetectorEntities:
        """regex 化学式 + 逐词 MatDetector（与官方一致），避免整句误标。"""
        self.load()
        _ = max_length  # 保留参数兼容

        rx_names, rx_formulas = _regex_material_terms(text)
        word_ent = self._extract_by_words(text)

        names = list(rx_names) + list(word_ent.material_names)
        formulas = list(rx_formulas) + list(word_ent.material_formulas)
        return _merge_entity_lists(names, formulas)


@lru_cache(maxsize=1)
def get_matdetector_service() -> MatDetectorService:
    return MatDetectorService()


def heuristic_metric_terms(text: str) -> List[str]:
    """从光电探测器类问题中抽取指标检索词（不依赖模型）。"""
    u = (text or "").lower()
    terms: List[str] = []
    rules = [
        (["detectivity", "d*", "jones", "探测率", "比探测"], ["detectivity", "specific detectivity", "Jones"]),
        (["response time", "响应时间"], ["response time"]),
        (["dark current", "暗电流"], ["dark current"]),
        (["1550"], ["1550", "1550 nm"]),
        (["300k", "300 k"], ["300 K"]),
        (["photodetector", "光电探测器", "探测器"], ["photodetector"]),
    ]
    for keys, kws in rules:
        if any(k in u for k in keys):
            terms.extend(kws)
    return list(dict.fromkeys(terms))


def parse_numeric_objectives(text: str) -> List[dict]:
    """解析常见数值约束（用于过滤说明，非严格单位换算）。"""
    objectives: List[dict] = []
    u = text or ""

    m = re.search(
        r"d\s*\*?\s*[>＞]\s*([\d.]+)\s*[x×]\s*10\s*\^?\s*(\d+)",
        u,
        re.I,
    )
    if m:
        val = float(m.group(1)) * (10 ** int(m.group(2)))
    else:
        m = re.search(
            r"d\s*\*?\s*[>＞]\s*([\d.eE×x10\^\-\+]+)\s*(jones)?",
            u,
            re.I,
        )
        if m:
            raw = m.group(1).replace("×", "e").replace("x10", "e").replace("^", "")
            try:
                val = float(raw)
            except ValueError:
                val = 5e11
        else:
            m = None
    if m:
        objectives.append(
            {
                "metric": "specific detectivity",
                "op": ">",
                "value": val,
                "unit": "Jones",
            }
        )

    m = re.search(r"响应时间\s*[<＜]\s*([\d.]+)\s*ps", u, re.I)
    if not m:
        m = re.search(r"response\s*time\s*[<＜]\s*([\d.]+)\s*ps", u, re.I)
    if m:
        objectives.append(
            {"metric": "response time", "op": "<", "value": float(m.group(1)), "unit": "ps"}
        )

    m = re.search(r"暗电流\s*[<＜]\s*([\d.]+)\s*nA", u, re.I)
    if not m:
        m = re.search(r"dark\s*current\s*[<＜]\s*([\d.]+)\s*nA", u, re.I)
    if m:
        objectives.append(
            {"metric": "dark current", "op": "<", "value": float(m.group(1)), "unit": "nA"}
        )

    if re.search(r"1550\s*nm|1550nm", u, re.I):
        objectives.append({"metric": "wavelength", "op": "=", "value": 1550, "unit": "nm"})
    if re.search(r"300\s*k|300k", u, re.I):
        objectives.append({"metric": "temperature", "op": "=", "value": 300, "unit": "K"})

    return objectives
