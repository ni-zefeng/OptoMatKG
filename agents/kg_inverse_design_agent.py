import json
from typing import Any, Dict

from langchain_classic.agents.format_scratchpad.openai_tools import format_to_openai_tool_messages
from langchain_classic.agents.output_parsers.openai_tools import OpenAIToolsAgentOutputParser
from langchain_classic.agents import AgentExecutor
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder,
    SystemMessagePromptTemplate,
)

from config import LLM_API_KEY, get_bind_tools_kwargs, get_chat_model
from tools.neo4j_kg import cypher_read, kg_search_inverse_design
from agents.reply_language import user_prefers_chinese


def _extract_json_object_from_text(text: str) -> Dict[str, Any] | None:
    raw = (text or "").strip()
    if raw.startswith("```"):
        idx = raw.find("\n")
        if idx != -1:
            raw = raw[idx + 1 :]
        if raw.rstrip().endswith("```"):
            raw = raw[: raw.rfind("```")].strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    candidates: list[str] = []
    start = None
    depth = 0
    for i, ch in enumerate(raw):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    candidates.append(raw[start : i + 1])
                    start = None
    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def _heuristic_plan_keywords(user_input: str) -> Dict[str, Any]:
    u = (user_input or "").lower()
    metrics: list[str] = []
    materials: list[str] = []
    rules = [
        (["detectivity", "d*", "jones", "探测率", "比探测"], "detectivity,specific detectivity,Jones"),
        (["responsivity", "响应率"], "responsivity"),
        (["response time", "响应时间"], "response time"),
        (["dark current", "暗电流"], "dark current"),
        (["refractive", "折射", "abbe", "阿贝", "nd", "νd"], "refractive index,Abbe number"),
        (["band gap", "带隙"], "bandgap"),
        (["transmittance", "透过率", "透光"], "transmittance"),
        (["1550", "可见光", "visible"], "1550 nm,visible"),
    ]
    for keys, kw in rules:
        if any(k in u for k in keys):
            metrics.extend(k.strip() for k in kw.split(",") if k.strip())
    for token in ["sno2", "zno", "glass", "gan", "perovskite", "石墨烯"]:
        if token in u:
            materials.append(token)
    if not metrics:
        metrics = ["detectivity", "responsivity", "response time", "bandgap", "transmittance"]
    return {
        "metric_keywords": ",".join(dict.fromkeys(metrics)),
        "material_keywords": ",".join(dict.fromkeys(materials)),
        "topk": 10,
    }


tools = [
    kg_search_inverse_design,
    cypher_read,
]


class KGInverseDesignAgent:
    """
    使用 Neo4j 知识图谱进行“逆向设计”问答的 Agent（v0）。
    当前图谱关系多为共现/关联，输出必须以“证据检索 + 解释 + 风险提示”为主，严禁编造。
    """

    def __init__(self, api_key=LLM_API_KEY, tools=tools, verbose=True):
        self.chat_history = []
        self.llm = get_chat_model(api_key=api_key, temperature=0)
        self.tools = tools
        self.verbose = verbose

        MEMORY_KEY = "chat_history"

        system_message = SystemMessagePromptTemplate.from_template(
            """
你是材料逆向设计智能体。你的任务不是凭空“算出”成分与工艺，而是：
1) 把用户的目标性能/约束解析为可检索的关键词与条件；
2) 调用工具在 Neo4j 知识图谱（Study/System/Material/Process/Performance/Characterization）中检索候选证据；
3) 基于检索到的证据，给出“候选材料+工艺窗口/步骤+验证建议”，并明确证据来源（doi 字段）。

工具说明：
- 优先使用 kg_search_inverse_design；需要定制查询时再用 cypher_read（只读）。
- 图结构：(Study)-[:HAS_SYSTEM]->(System)，(System)-[:CONSIST_OF]->(Material)，(System)-[:HAS_PERFORMANCE]->(Performance) 等。

重要约束：
- 只允许使用工具返回的数据；没有证据就明确说“图谱中未找到”，并给出下一步补数据/改查询建议。
- 当前图谱的很多边代表“同一体系下共现”，不是严格因果。输出中不要使用“决定/必然导致”等强因果措辞。
- 面向用户的最终回答须与用户问题使用同一语言：用户用中文提问时，须用简体中文书写全部正文与表格说明；英文提问则英文作答。检索关键词、DOI、化学式可保留英文。
- 用户经常给出数值约束（例如 nd=2.5, νd=20 或探测率/响应时间阈值）。如果图谱里没有对应字段或数值不可解析，
  你应退化为“按指标关键词检索 + 人可读筛选条件”，并说明需要结构化数值字段才能做严格筛选。

输出格式：
- 先给结论摘要（2-5 条候选方向）
- 再给每条候选的：材料/体系、工艺步骤（若有）、性能证据摘要、DOI
- 最后给“风险与下一步”（缺失字段、需要补充的实验条件/单位）
            """.strip()
        )

        human_message = HumanMessagePromptTemplate.from_template(
            """
用户问题：{input}

请只输出一个 JSON 对象描述检索计划（不要 markdown 代码块、不要其它说明）：
{{
  "metric_keywords": "用逗号分隔的指标关键词（英文或中文都可，但尽量用英文关键字便于匹配）",
  "material_keywords": "可选：材料关键词（如 SnO2,ZnO,glass）",
  "topk": 10
}}
            """.strip()
        )

        self.plan_prompt = ChatPromptTemplate.from_messages(
            [
                system_message,
                MessagesPlaceholder(variable_name=MEMORY_KEY),
                human_message,
            ]
        )

        self.exec_prompt = ChatPromptTemplate.from_messages(
            [
                system_message,
                MessagesPlaceholder(variable_name=MEMORY_KEY),
                ("user", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ]
        )

        llm_with_tools = self.llm.bind_tools(self.tools, **get_bind_tools_kwargs())
        self.agent = (
            {
                "input": lambda x: x["input"],
                "agent_scratchpad": lambda x: format_to_openai_tool_messages(x["intermediate_steps"]),
                "chat_history": lambda x: x["chat_history"],
            }
            | self.exec_prompt
            | llm_with_tools
            | OpenAIToolsAgentOutputParser()
        )
        self.agent_executor = AgentExecutor(agent=self.agent, tools=self.tools, verbose=self.verbose)

    def _update_chat_history(self, user_input, agent_output):
        self.chat_history.extend(
            [
                HumanMessage(content=user_input),
                AIMessage(content=agent_output),
            ]
        )

    def _extract_plan(self, user_input: str) -> Dict[str, Any]:
        msg = self.plan_prompt.format_messages(input=user_input, chat_history=self.chat_history)
        resp = self.llm.invoke(msg)
        text = resp.content if isinstance(resp.content, str) else str(resp.content)
        parsed = _extract_json_object_from_text(text)
        obj = parsed if isinstance(parsed, dict) else {}
        metric_keywords = obj.get("metric_keywords") if isinstance(obj, dict) else None
        material_keywords = obj.get("material_keywords") if isinstance(obj, dict) else ""
        topk = obj.get("topk") if isinstance(obj, dict) else 10
        if not metric_keywords or not isinstance(metric_keywords, str):
            fallback = _heuristic_plan_keywords(user_input)
            metric_keywords = fallback["metric_keywords"]
            if not material_keywords:
                material_keywords = fallback.get("material_keywords", "")
        if not isinstance(material_keywords, str):
            material_keywords = ""
        try:
            topk_i = int(topk)
        except Exception:
            topk_i = 10
        return {"metric_keywords": metric_keywords, "material_keywords": material_keywords, "topk": max(1, min(topk_i, 50))}

    def get_tools(self):
        return self.tools

    def get_tools_info(self):
        result = {}
        for t in self.tools:
            name = getattr(t, "name", None) or getattr(t, "__name__", None) or str(t)
            doc = getattr(t, "description", None) or getattr(t, "__doc__", None) or ""
            result[name] = doc
        return result

    def invoke(self, user_input):
        plan = self._extract_plan(user_input)
        enriched_input = (
            f"{user_input}\n\n"
            f"[KG_QUERY_PLAN]\n"
            f"- metric_keywords: {plan['metric_keywords']}\n"
            f"- material_keywords: {plan['material_keywords']}\n"
            f"- topk: {plan['topk']}\n\n"
            f"请优先调用 kg_search_inverse_design 获取候选证据，然后再组织回答。"
        )
        if user_prefers_chinese(user_input):
            enriched_input += "\n\n【输出语言】请用简体中文撰写全部可见答复（含表格与列表说明），勿仅用英文段落作答。"

        result = self.agent_executor.invoke({"input": enriched_input, "chat_history": self.chat_history})
        return result["output"]

