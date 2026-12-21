import json
import logging
import re
import time

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agents.reply_language import (
    build_kg_answer_human_message,
    general_assistant_system_message,
    kg_final_system_message,
)
from kg.evidence_quality import RETRIEVAL_EMPTY, summarize_objectives_for_prompt
from config import LLM_API_KEY, get_chat_model
from tools.neo4j_kg import kg_search_inverse_design

logger = logging.getLogger(__name__)

_DEFAULT_AGENTS_DICT: dict | None = None


def build_default_agents_dict() -> dict:
    """按需加载 OptoMatKG 相关子模块。"""
    from agents.general_chat_agent import GeneralChatAgent
    from agents.ga_agent import GAAgent
    from agents.kg_inverse_design_agent import KGInverseDesignAgent

    return {
        "KGInverseDesignAgent": KGInverseDesignAgent(),
        "GAAgent": GAAgent(),
        "GeneralChatAgent": GeneralChatAgent(),
    }


def get_default_agents_dict() -> dict:
    global _DEFAULT_AGENTS_DICT
    if _DEFAULT_AGENTS_DICT is None:
        _DEFAULT_AGENTS_DICT = build_default_agents_dict()
    return _DEFAULT_AGENTS_DICT


SUB_AGENT_NAMES = frozenset({
    "KGInverseDesignAgent",
    "GAAgent",
    "GeneralChatAgent",
})


# 兼容旧代码：首次访问时再实例化（须实现 __contains__ / get，否则 `x in agents` 恒为 False）
class _LazyAgentsDict(dict):
    def _ensure_loaded(self) -> None:
        global _DEFAULT_AGENTS_DICT
        if _DEFAULT_AGENTS_DICT is None:
            get_default_agents_dict()
        if not self:
            self.update(_DEFAULT_AGENTS_DICT)

    def __missing__(self, key):
        self._ensure_loaded()
        return dict.__getitem__(self, key)

    def __contains__(self, key):
        if dict.__contains__(self, key):
            return True
        return key in SUB_AGENT_NAMES

    def get(self, key, default=None):
        if key not in SUB_AGENT_NAMES:
            return default
        try:
            return self[key]
        except KeyError:
            return default

    def keys(self):
        self._ensure_loaded()
        return super().keys()

    def items(self):
        self._ensure_loaded()
        return super().items()

    def values(self):
        self._ensure_loaded()
        return super().values()


agents_dict = _LazyAgentsDict()

AGENT_ROUTING_CATALOG = """
- GeneralChatAgent: 闲聊、问候、系统能力说明等一般对话
- KGInverseDesignAgent: OptoMatKG 知识图谱逆向设计检索（成分-工艺-性能、DOI 证据）
- GAAgent: 遗传/进化算法优化材料配比与 Pareto 前沿（可结合 KG 候选或自定义 design_space）
""".strip()


class MatReasonAgent:
    def __init__(self, api_key=LLM_API_KEY, agents_dict=None, verbose=True):
        self.chat_history = []
        self.llm = get_chat_model(api_key=api_key, temperature=0)
        self._custom_agents_dict = agents_dict is not None
        self.agents = agents_dict if self._custom_agents_dict else _LazyAgentsDict()
        self.verbose = verbose

        # 自定义 agents_dict 时用真实工具说明；默认用轻量目录（懒加载子 Agent）
        self.routing_catalog = (
            str(self._gather_tools_info())
            if self._custom_agents_dict
            else AGENT_ROUTING_CATALOG
        )

        # Initial selection prompt for determining which agent to use
        self.selection_prompt = ChatPromptTemplate.from_messages([
            ("system", """
             You are the OptoMatKG orchestrator. Select exactly one module for the user request.
             For inverse design questions based on the Neo4j knowledge graph (composition + process + performance) use KGInverseDesignAgent.
             For genetic/evolutionary optimization of composition, alloy fractions, or Pareto material design use GAAgent.
             For general chat, capability explanation, and non-tool questions use GeneralChatAgent.
             Return exactly one JSON object and nothing else.
             The JSON schema is:
             {{
               "selected_agent": "KGInverseDesignAgent | GAAgent | GeneralChatAgent | NONE",
               "reason": "short reason"
             }}
             Do not answer the user's materials question directly.
             Do not fabricate materials properties or scientific results.
             Only select the best module for the request.
             """),
            ("system", "Available modules:\n{routing_catalog}"),
            ("user", "{input}"),
        ])

        # Placeholder for the current agent and executor
        self.agent = None
        self.agent_executor = None

    def _gather_tools_info(self):
        """Dynamically gathers available tools and their docstrings from all agents."""
        tools_info = {}
        for agent_name, agent in self.agents.items():
            tools_info[agent_name] = agent.get_tools_info()
        return tools_info

    def _extract_json_object(self, text):
        candidates = []
        start = None
        depth = 0

        for idx, char in enumerate(text):
            if char == "{":
                if depth == 0:
                    start = idx
                depth += 1
            elif char == "}":
                if depth > 0:
                    depth -= 1
                    if depth == 0 and start is not None:
                        candidates.append(text[start : idx + 1])
                        start = None

        for candidate in reversed(candidates):
            try:
                obj = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
        return None

    def _extract_agent_name(self, response_text):
        json_obj = self._extract_json_object(response_text)
        if isinstance(json_obj, dict):
            agent_name = json_obj.get("selected_agent")
            if isinstance(agent_name, str) and agent_name in SUB_AGENT_NAMES:
                return agent_name

        for agent_name in SUB_AGENT_NAMES:
            if agent_name in response_text:
                return agent_name

        normalized = response_text.lower()
        if any(k in normalized for k in [
            "neo4j", "knowledge graph", "知识图谱", "kg", "inverse design", "逆向设计",
            "工艺", "synthesis", "process", "探测率", "响应时间", "responsivity", "detectivity",
            "abbe", "νd", "nd", "refractive index", "optical glass", "光学玻璃"
        ]):
            return "KGInverseDesignAgent"
        if any(k in normalized for k in ["genetic", "nsga", "moead", "pareto", "遗传", "ga "]):
            return "GAAgent"

        return None

    def _heuristic_select_agent(self, user_input):
        normalized = user_input.lower()

        if any(keyword in normalized for keyword in [
            "genetic algorithm",
            "ga optimize",
            "nsga",
            "moead",
            "pareto",
            "遗传",
            "进化算法",
            "遗传算法",
            "优化配比",
            "multi-objective",
        ]):
            return "GAAgent"

        if self._is_kg_inverse_design_intent(user_input, normalized):
            return "KGInverseDesignAgent"

        return "KGInverseDesignAgent"

    @staticmethod
    def _is_kg_inverse_design_intent(user_input: str, normalized: str | None = None) -> bool:
        """知识图谱 / 逆向设计类问题（含中文光电探测器场景）。"""
        n = normalized if normalized is not None else (user_input or "").lower()
        u = user_input or ""
        kg_keywords = [
            "neo4j",
            "knowledge graph",
            "kg",
            "inverse design",
            "工艺",
            "知识图谱",
            "逆向设计",
            "探测率",
            "比探测",
            "响应时间",
            "暗电流",
            "responsivity",
            "detectivity",
            "dark current",
            "response time",
            "photodetector",
            "光电探测器",
            "探测器",
            "doi",
            "文献",
            "候选",
            "abbe",
            "νd",
            "nd",
            "refractive index",
            "optical glass",
            "光学玻璃",
            "1550",
            "jones",
        ]
        if any(k in n or k in u for k in kg_keywords):
            return True
        if re.search(r"d\s*[\*＊]", u, re.I) or "jones" in n:
            return True
        if ("工艺" in u or "process" in n) and (
            "性能" in u or "performance" in n or "探测" in u or "响应" in u
        ):
            return True
        return False

    def _select_agent(self, user_input):
        """Determines the appropriate agent for the input."""
        # 强规则优先：典型逆向设计 / 图谱问题，避免 LLM 误路由且绕过空 LazyDict 的 in 误判
        rule_agent = self._heuristic_select_agent(user_input)
        if rule_agent == "KGInverseDesignAgent" and self._is_kg_inverse_design_intent(user_input):
            logger.info("规则路由（KG 逆向设计）: %s", rule_agent)
            return self.agents[rule_agent]

        logger.info("开始 LLM 路由选择智能体…")
        t0 = time.perf_counter()
        formatted_prompt = self.selection_prompt.format(
            routing_catalog=self.routing_catalog,
            input=f"Which agent should handle this request? {user_input}",
        )
        response = self.llm.invoke(formatted_prompt)
        dt = time.perf_counter() - t0
        raw = response.content.strip() if isinstance(response.content, str) else str(response.content)
        logger.info("LLM 路由完成，耗时 %.2fs；原始回复（前 400 字）: %s", dt, raw[:400])
        if self.verbose:
            print(f"LLM Agent Selector Response:\n{raw}")

        agent_name = self._extract_agent_name(response.content)
        if agent_name not in SUB_AGENT_NAMES:
            agent_name = None
        if agent_name is None:
            agent_name = self._heuristic_select_agent(user_input)
            if agent_name:
                logger.info("启发式补选智能体: %s", agent_name)

        if agent_name in SUB_AGENT_NAMES:
            logger.info("最终选用智能体: %s", agent_name)
            if self.verbose:
                print(f"Selected agent: {agent_name}")
            return self.agents[agent_name]
        logger.warning("未能解析有效智能体，将尝试 GeneralChatAgent 或兜底")
        return None

    def _update_chat_history(self, user_input, agent_output):
        self.chat_history.extend([
            HumanMessage(content=user_input),
            AIMessage(content=agent_output),
        ])

    def invoke(self, user_input):
        """Main user interface — selects the agent and runs the appropriate toolchain."""
        selected_agent = self._select_agent(user_input)

        if selected_agent:
            inputs = {
                "input": user_input,
                "chat_history": self.chat_history,
            }
            response = selected_agent.invoke(inputs)

            # if isinstance(response, dict):
            #     output_text = response.get("output", "")
            # else:
            #     output_text = str(response)

            self._update_chat_history(user_input, response)
            return response
        else:
            # 默认兜底到通用对话 agent，避免 UI 里频繁出现 NONE
            try:
                general = self.agents["GeneralChatAgent"]
                response = general.invoke(user_input)
                self._update_chat_history(user_input, response)
                return response
            except Exception:
                logger.exception("GeneralChatAgent 兜底失败")

            fallback = "未能识别应使用的子智能体，请换一种问法或检查 LLM 路由配置。"
            self._update_chat_history(user_input, fallback)
            return {"output": fallback}

    def invoke_stream(self, user_input, force_agent: str | None = None):
        """
        流式对话入口：
        - 对 GeneralChatAgent：直接流式输出
        - 对 KGInverseDesignAgent：流式展示步骤（解析/检索/生成），并流式输出最终回答
        其它 agent 暂时回退为一次性 invoke（最后一次 yield）。

        force_agent: 调试时可指定子 Agent 名称，跳过 LLM 路由（正常 UI 勿用）。
        """
        try:
            logger.info("invoke_stream 开始，用户输入长度=%d", len(user_input or ""))
            if force_agent and force_agent in SUB_AGENT_NAMES:
                selected_agent = self.agents[force_agent]
                logger.info("强制使用智能体: %s（跳过路由）", force_agent)
                yield f"**MatReason 调试路由** → `{force_agent}`\n\n"
            else:
                yield "MatReason 正在分配任务…\n"
                selected_agent = self._select_agent(user_input)
                if selected_agent is None:
                    selected_agent = self.agents["GeneralChatAgent"]
                    logger.info("路由为空，回退到 GeneralChatAgent")

            if selected_agent is None:
                yield "未能分配子智能体，请检查服务日志。\n"
                return

            agent_name = type(selected_agent).__name__
            if not force_agent:
                yield f"**已分配** → `{agent_name}`\n\n"

            # 1) 通用闲聊：纯文本流式
            if type(selected_agent).__name__ == "GeneralChatAgent":
                logger.info("路径: GeneralChatAgent 流式生成")
                llm = selected_agent.llm
                stream_messages = [
                    SystemMessage(content=general_assistant_system_message(user_input)),
                    HumanMessage(content=user_input),
                ]
                t_stream = time.perf_counter()
                n_chunks = 0
                acc = ""
                for chunk in llm.stream(stream_messages):
                    piece = getattr(chunk, "content", "") or ""
                    acc += piece
                    n_chunks += 1
                    if n_chunks == 1:
                        logger.info("首 token 到达，距流式开始 %.2fs", time.perf_counter() - t_stream)
                    yield acc
                logger.info(
                    "GeneralChatAgent 完成: chunk=%d, 总耗时 %.2fs, 回复长度=%d",
                    n_chunks,
                    time.perf_counter() - t_stream,
                    len(acc),
                )
                self._update_chat_history(user_input, acc)
                return

            # 2) KG 逆向设计：步骤可视化 + 最终回答流式
            if type(selected_agent).__name__ == "KGInverseDesignAgent":
                from kg.inverse_design_pipeline import run_inverse_design_retrieval

                logger.info("路径: KGInverseDesignAgent")
                yield (
                    "正在检索：LLM 规范化 → **MP 预筛** → **MatReason 语义** → "
                    "**候选成分** → **KG 工艺反查** …\n"
                )
                t_kg = time.perf_counter()
                retrieval = run_inverse_design_retrieval(
                    user_input,
                    kg_search=kg_search_inverse_design.invoke,
                )
                id_plan = retrieval.plan
                mp_llm = getattr(id_plan, "mp_search_formulas", None) or []
                yield (
                    f"- metric_keywords: {id_plan.metric_keywords}\n"
                    f"- material_keywords: {id_plan.material_keywords or '(空)'}\n"
                    f"- MP 检索化学式(LLM/动态): {', '.join(mp_llm[:8]) or '(无)'}\n"
                    f"- semantic_query: {(id_plan.semantic_query or '')[:80]}…\n"
                    f"- topk: {id_plan.topk}\n"
                    f"- objectives: {id_plan.objectives}\n"
                )
                evidence_json = retrieval.evidence_json
                evidence_list = retrieval.evidence
                logger.info(
                    "检索流水线完成 stages=%s 耗时 %.2fs 命中=%d",
                    retrieval.stages,
                    time.perf_counter() - t_kg,
                    retrieval.hit_count,
                )
                if retrieval.stages:
                    yield f"- 检索阶段: {' → '.join(retrieval.stages)}\n"
                if retrieval.mp_prescreen:
                    mp_top = ", ".join(
                        f"{r.get('formula')} (Eg={r.get('band_gap_ev')} eV)"
                        for r in retrieval.mp_prescreen[:5]
                    )
                    yield f"- **MP 预筛成分**: {mp_top}\n"
                if retrieval.candidate_materials:
                    names = ", ".join(
                        c.get("material", "") for c in retrieval.candidate_materials[:8]
                    )
                    yield f"- **候选成分（MP+MatReason）**: {names}\n"
                if retrieval.semantic_hits:
                    yield f"- MatReason 语义 Top-3 分数: {retrieval.semantic_hits[:3]}\n"
                if retrieval.matdetector_entities:
                    terms = retrieval.matdetector_entities.all_material_terms()
                    if terms:
                        yield f"- MatDetector 识别材料: {', '.join(terms)}\n"
                if retrieval.follow_up_agents:
                    yield (
                        "- 建议后续模块: "
                        + ", ".join(retrieval.follow_up_agents)
                        + "\n"
                    )
                yield f"- 回答模式: **{retrieval.retrieval_mode}**（adequate=严格证据，其余=语义+领域混合）\n"
                hybrid_reply = retrieval.use_hybrid_answer
                if (
                    not evidence_list
                    and not retrieval.semantic_context
                    and retrieval.retrieval_mode == RETRIEVAL_EMPTY
                ):
                    empty_msg = (
                        "检索完成：知识图谱与语义索引均未命中。\n"
                        "请先运行 `python kg/build_system_embeddings.py`，并确认 Neo4j 已导入。\n"
                        f"建议后续: {', '.join(retrieval.follow_up_agents) or 'KGInverseDesignAgent'}"
                    )
                    yield empty_msg
                    self._update_chat_history(user_input, empty_msg)
                    return
                if hybrid_reply:
                    yield "图谱证据不足以验证全部指标，将结合 **MatReason 语义卡片** 与领域知识生成建议性回答…\n"
                objectives_summary = summarize_objectives_for_prompt(id_plan.objectives)
                kg_messages = [
                    SystemMessage(
                        content=kg_final_system_message(user_input, retrieval.retrieval_mode)
                    ),
                    HumanMessage(
                        content=build_kg_answer_human_message(
                            user_input,
                            evidence_json=evidence_json,
                            retrieval_mode=retrieval.retrieval_mode,
                            stages=retrieval.stages,
                            follow_up_agents=retrieval.follow_up_agents,
                            objectives_summary=objectives_summary,
                            semantic_context_json=retrieval.semantic_context_json,
                            candidate_materials_json=retrieval.candidate_materials_json,
                            mp_prescreen_json=retrieval.mp_prescreen_json,
                        )
                    ),
                ]
                yield "正在生成答案…"
                llm = selected_agent.llm
                t_stream = time.perf_counter()
                n_chunks = 0
                acc = ""
                for chunk in llm.stream(kg_messages):
                    piece = getattr(chunk, "content", "") or ""
                    acc += piece
                    n_chunks += 1
                    if n_chunks == 1:
                        logger.info("最终回答首 token 到达，距流式开始 %.2fs", time.perf_counter() - t_stream)
                    yield acc
                logger.info(
                    "KG 最终生成完成: chunk=%d, 流式耗时 %.2fs, 回复长度=%d "
                    "（若明显未完句可增大 .env 中 LLM_MAX_TOKENS，当前默认见 config）",
                    n_chunks,
                    time.perf_counter() - t_stream,
                    len(acc),
                )
                if not acc.strip():
                    logger.warning(
                        "模型流式返回空正文：请检查 vLLM SSE 的 delta.content 或换用兼容模型"
                    )
                self._update_chat_history(user_input, acc)
                return

            # 3) 其它 agent：直接调用已选子 Agent（勿再 invoke 重路由）
            logger.info("路径: 其它 agent 非流式 -> %s", type(selected_agent).__name__)
            out = selected_agent.invoke({
                "input": user_input,
                "chat_history": self.chat_history,
            })
            if isinstance(out, dict):
                text = out.get("output", str(out))
            else:
                text = str(out)
            self._update_chat_history(user_input, text)
            yield text
        except Exception as e:
            logger.exception("invoke_stream 失败")
            yield f"\n\n【后端错误】{e!s}\n（完整堆栈已打印到终端）"