"""
逆向设计：用 LLM 把自然语言问题规范为检索计划（替代大量正则 / MatDetector 抽词）。

失败时回退到 kg.matdetector_service 中的启发式规则。
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage

from config import get_chat_model
from kg.matdetector_service import heuristic_metric_terms, parse_numeric_objectives

logger = logging.getLogger(__name__)

_SYSTEM = """你是材料逆向设计查询规范化助手。根据用户问题输出唯一 JSON（不要 markdown）：
{
  "metric_keywords": "逗号分隔，英文为主，便于检索文献指标",
  "material_keywords": "逗号分隔材料/化学式/材料族，无则空字符串",
  "semantic_query": "一段英文检索描述，概括应用场景、关键性能与材料类型，用于向量相似度",
  "mp_search_formulas": ["化学式或 MP 可识别的简式，如 InGaAs, TiO2, LiFePO4"],
  "topk": 10
}
要求：
- 根据用户问题的应用领域（探测器/电池/催化/薄膜等）推断可能相关的 mp_search_formulas，3–12 个，须为真实化学式或常见合金简写；
- 用户已提到的材料必须列入 material_keywords 与 mp_search_formulas；
- 不要套用固定列表；问题与光伏无关时不要输出 InGaAs 等探测器材料；
- 无法推断材料时 mp_search_formulas 用空数组 []，不要瞎编。"""


def _extract_json(text: str) -> Dict[str, Any] | None:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1]
        if "```" in raw:
            raw = raw[: raw.rfind("```")]
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(raw[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def normalize_inverse_design_query(
    user_query: str,
    *,
    use_llm: bool = True,
    default_topk: int = 20,
) -> Dict[str, Any]:
    """
    返回 dict: metric_keywords, material_keywords, semantic_query, mp_search_formulas, topk, objectives
    """
    objectives = parse_numeric_objectives(user_query)
    fallback_metrics = ",".join(heuristic_metric_terms(user_query)) or "materials"
    base = {
        "metric_keywords": fallback_metrics,
        "material_keywords": "",
        "semantic_query": user_query.strip(),
        "mp_search_formulas": [],
        "topk": default_topk,
        "objectives": objectives,
    }

    if not use_llm:
        return base

    try:
        llm = get_chat_model(temperature=0)
        resp = llm.invoke(
            [
                SystemMessage(content=_SYSTEM),
                HumanMessage(content=user_query),
            ]
        )
        content = resp.content if isinstance(resp.content, str) else str(resp.content)
        obj = _extract_json(content)
        if not obj:
            logger.warning("查询规范化 JSON 解析失败，使用启发式回退")
            return base
        base["metric_keywords"] = str(
            obj.get("metric_keywords") or base["metric_keywords"]
        ).strip()
        base["material_keywords"] = str(obj.get("material_keywords") or "").strip()
        base["semantic_query"] = str(
            obj.get("semantic_query") or user_query
        ).strip()
        raw_mp = obj.get("mp_search_formulas")
        if isinstance(raw_mp, list):
            base["mp_search_formulas"] = [
                str(x).strip() for x in raw_mp if x and str(x).strip()
            ]
        elif isinstance(raw_mp, str) and raw_mp.strip():
            base["mp_search_formulas"] = [
                t.strip() for t in raw_mp.split(",") if t.strip()
            ]
        try:
            base["topk"] = max(1, min(int(obj.get("topk", default_topk)), 50))
        except (TypeError, ValueError):
            base["topk"] = default_topk
        return base
    except Exception as e:
        logger.warning("LLM 查询规范化失败: %s", e)
        return base


def plan_from_normalized(
    user_query: str, normalized: Dict[str, Any]
) -> "InverseDesignPlan":
    from kg.inverse_design_pipeline import InverseDesignPlan

    return InverseDesignPlan(
        user_query=user_query,
        metric_keywords=normalized.get("metric_keywords", ""),
        material_keywords=normalized.get("material_keywords", ""),
        mp_search_formulas=list(normalized.get("mp_search_formulas") or []),
        topk=int(normalized.get("topk", 20)),
        objectives=normalized.get("objectives") or parse_numeric_objectives(user_query),
    )
