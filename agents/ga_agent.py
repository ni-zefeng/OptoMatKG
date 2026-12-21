"""
GAAgent：在 KG/MP 给出的设计空间内运行 pymoo 多目标进化优化。
"""

from __future__ import annotations

import json

from langchain_classic.agents import AgentExecutor
from langchain_classic.agents.format_scratchpad.openai_tools import format_to_openai_tool_messages
from langchain_classic.agents.output_parsers.openai_tools import OpenAIToolsAgentOutputParser
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
    SystemMessagePromptTemplate,
)
from langchain_openai import ChatOpenAI

from config import LLM_API_KEY, get_bind_tools_kwargs, get_chat_openai_kwargs
from tools.ga_inverse_design import GAOptimizeTool

tools = [GAOptimizeTool()]


class GAAgent:
    """
    遗传 / 进化优化 Agent。
    核心计算在 tools.ga_inverse_design（pymoo），LLM 负责解析参数与解释 Pareto 结果。
    """

    def __init__(self, api_key=LLM_API_KEY, tools=tools, verbose=True):
        self.chat_history = []
        self.llm = ChatOpenAI(**get_chat_openai_kwargs(api_key=api_key, temperature=0))
        self.tools = tools
        self.verbose = verbose

        MEMORY_KEY = "chat_history"
        self.prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessagePromptTemplate.from_template(
                    """
                    你是材料逆向设计中的 **遗传/进化优化（GA）Agent**。
                    使用 run_ga_material_optimization 在通用设计空间内搜索 Pareto 最优配方。
                    支持算法：NSGA-II（默认）、NSGA-III、MOEA/D、SMS-EMOA、差分进化 DE。
                    适应度包括：带隙与目标波长匹配、MatReason 语义相似度、（可选）KG 工艺覆盖。
                    规则：
                    - 若用户提供了 KG 检索 context JSON，原样传入 context_json；
                    - 若用户指定自定义 variables / material_pool，写入 design_space_json；
                    - 运行后必须用中文总结 Pareto 前沿：配方、带隙代理、语义分、目标损失；
                    - 勿声称已满足器件级 D* / 暗电流（GA 不计算这些）；
                    - 说明结果为 **计算候选**，需实验或 DFT 验证。
                    """
                ),
                MessagesPlaceholder(variable_name=MEMORY_KEY),
                ("user", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ]
        )
        llm_with_tools = self.llm.bind_tools(tools, **get_bind_tools_kwargs())
        self.agent = (
            {
                "input": lambda x: x["input"],
                "agent_scratchpad": lambda x: format_to_openai_tool_messages(
                    x["intermediate_steps"]
                ),
                "chat_history": lambda x: x["chat_history"],
            }
            | self.prompt
            | llm_with_tools
            | OpenAIToolsAgentOutputParser()
        )
        self.agent_executor = AgentExecutor(agent=self.agent, tools=tools, verbose=verbose)

    def get_tools(self):
        return self.tools

    def get_tools_info(self):
        return {tool.name: tool.description for tool in self.tools}

    def invoke(self, user_input: str, *, context_json: str = "") -> str:
        prompt = user_input
        if context_json.strip():
            prompt = (
                f"{user_input}\n\n"
                f"[INVERSE_DESIGN_CONTEXT_JSON]\n{context_json}\n"
                "请调用 run_ga_material_optimization 并解释 Pareto 结果。"
            )
        result = self.agent_executor.invoke(
            {"input": prompt, "chat_history": self.chat_history}
        )
        out = result.get("output", str(result))
        self.chat_history.extend(
            [HumanMessage(content=user_input), AIMessage(content=out)]
        )
        return out

    def run_with_context(self, ctx, **ga_kwargs) -> dict:
        """无 LLM，直接跑 GA（供 master 编排）。"""
        from tools.ga_inverse_design import run_ga_from_context

        return run_ga_from_context(ctx, **ga_kwargs)
