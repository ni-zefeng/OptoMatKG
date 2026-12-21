"""
LangChain 工具：通用材料逆向设计遗传 / 进化优化（pymoo）。
"""

from __future__ import annotations

import json
import logging
from typing import Optional, Type

from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from kg.design_context import InverseDesignContext
from ga.design_space import DesignSpace
from ga.optimizer import GAConfig, run_ga_optimization

logger = logging.getLogger(__name__)


class GAOptimizeInput(BaseModel):
    context_json: str = Field(
        default="{}",
        description=(
            "InverseDesignContext JSON（来自 KG 检索：user_query, objectives, "
            "candidate_materials, mp_prescreen, evidence 等）"
        ),
    )
    design_space_json: str = Field(
        default="",
        description=(
            "可选自定义设计空间 JSON：variables, material_pool, composition_mode, "
            "vegard_endmembers 等；留空则自动推断"
        ),
    )
    algorithm: str = Field(
        default="",
        description="nsga2 | nsga3 | moead | smsemoa | de；留空用环境变量 GA_ALGORITHM",
    )
    population_size: int = Field(default=0, description="种群大小，0=环境默认")
    generations: int = Field(default=0, description="代数，0=环境默认")


class GAOptimizeTool(BaseTool):
    name: str = "run_ga_material_optimization"
    description: str = """
    在通用设计空间内运行多目标进化算法（默认 NSGA-II），优化材料配比 / 合金分数 / 多材料权重。
    适应度：带隙与目标波长匹配、MatReason 语义相似度、（可选）KG 工艺覆盖。
    输入 context_json（KG 检索结果）与可选 design_space_json；返回 Pareto 前沿 JSON。
    适用于任意材料体系，不限于探测器。
    """
    args_schema: Type[BaseModel] = GAOptimizeInput

    def _run(
        self,
        context_json: str = "{}",
        design_space_json: str = "",
        algorithm: str = "",
        population_size: int = 0,
        generations: int = 0,
    ) -> str:
        ctx = InverseDesignContext.from_json(context_json)
        if design_space_json.strip():
            ctx.design_space = json.loads(design_space_json)

        ga_cfg = GAConfig.from_env()
        if algorithm.strip():
            from ga.optimizer import GAAlgorithm

            raw = algorithm.strip().lower()
            for a in GAAlgorithm:
                if a.value == raw:
                    ga_cfg.algorithm = a
                    break
        if population_size > 0:
            ga_cfg.population_size = population_size
        if generations > 0:
            ga_cfg.generations = generations

        space_override = None
        if ctx.design_space:
            space_override = DesignSpace.from_dict(ctx.design_space)

        try:
            from tools.neo4j_kg import kg_search_inverse_design

            kg_fn = kg_search_inverse_design.invoke
        except Exception:
            kg_fn = None

        result = run_ga_optimization(
            ctx,
            design_space=space_override,
            ga_config=ga_cfg,
            kg_search_fn=kg_fn,
        )
        ctx.ga_results = result.pareto_front
        ctx.ga_summary = result.to_dict()
        out = {
            "algorithm": result.algorithm,
            "config": result.config,
            "pareto_front": result.pareto_front,
            "best_single": result.best_single,
            "design_space": result.design_space.to_dict(),
            "context_with_results": ctx.to_dict(),
        }
        logger.info(
            "GA 完成 algorithm=%s pareto=%d",
            result.algorithm,
            len(result.pareto_front),
        )
        return json.dumps(out, ensure_ascii=False, indent=2)


def run_ga_from_context(
    ctx: InverseDesignContext,
    **kwargs,
) -> dict:
    """Python 直接调用（供 Agent / master 使用）。"""
    tool = GAOptimizeTool()
    raw = tool._run(
        context_json=ctx.to_json(),
        design_space_json=json.dumps(ctx.design_space) if ctx.design_space else "",
        **kwargs,
    )
    return json.loads(raw)
