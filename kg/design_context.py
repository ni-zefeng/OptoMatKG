"""
逆向设计上下文：KG 检索 → GA →（可选）DFT 等阶段之间传递的结构化数据。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class InverseDesignContext:
    user_query: str = ""
    objectives: List[dict] = field(default_factory=list)
    candidate_materials: List[dict] = field(default_factory=list)
    evidence: List[dict] = field(default_factory=list)
    mp_prescreen: List[dict] = field(default_factory=list)
    semantic_query: str = ""
    metric_keywords: str = ""
    design_space: Optional[dict] = None
    ga_results: List[dict] = field(default_factory=list)
    ga_summary: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "InverseDesignContext":
        if not data:
            return cls()
        return cls(
            user_query=str(data.get("user_query") or ""),
            objectives=list(data.get("objectives") or []),
            candidate_materials=list(data.get("candidate_materials") or []),
            evidence=list(data.get("evidence") or []),
            mp_prescreen=list(data.get("mp_prescreen") or []),
            semantic_query=str(data.get("semantic_query") or ""),
            metric_keywords=str(data.get("metric_keywords") or ""),
            design_space=data.get("design_space"),
            ga_results=list(data.get("ga_results") or []),
            ga_summary=dict(data.get("ga_summary") or {}),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "InverseDesignContext":
        try:
            return cls.from_dict(json.loads(text or "{}"))
        except json.JSONDecodeError:
            return cls()

    @classmethod
    def from_retrieval(cls, retrieval: Any) -> "InverseDesignContext":
        plan = getattr(retrieval, "plan", None)
        return cls(
            user_query=getattr(plan, "user_query", "") if plan else "",
            objectives=list(getattr(plan, "objectives", None) or []),
            candidate_materials=list(getattr(retrieval, "candidate_materials", None) or []),
            evidence=list(getattr(retrieval, "evidence", None) or []),
            mp_prescreen=list(getattr(retrieval, "mp_prescreen", None) or []),
            semantic_query=getattr(plan, "semantic_query", "") if plan else "",
            metric_keywords=getattr(plan, "metric_keywords", "") if plan else "",
        )


def merge_context_with_design_space(
    ctx: InverseDesignContext,
    design_space: Optional[dict] = None,
) -> InverseDesignContext:
    if design_space:
        ctx.design_space = design_space
    return ctx
