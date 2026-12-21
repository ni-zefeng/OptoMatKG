"""
根据用户输入约束最终回答语言。仅用字符启发式（不引入额外依赖），
减轻本地/开源模型默认输出英文技术段落的问题。
"""


def user_prefers_chinese(user_input: str) -> bool:
    text = user_input or ""
    return any("\u4e00" <= c <= "\u9fff" for c in text)


def kg_final_system_message(user_input: str, retrieval_mode: str = "adequate") -> str:
    """KG 流式最终一轮：单独 SystemMessage。retrieval_mode 见 kg.evidence_quality。"""
    hybrid = retrieval_mode in ("weak_partial", "semantic_only", "empty")
    if user_prefers_chinese(user_input):
        base = (
            "你是材料科学与光电探测器领域的逆向设计助手。\n"
            "【输出语言—必须执行】用户使用了中文：请用简体中文撰写完整答复，"
            "包括小结标题、段落与列表；仅保留 DOI、化学式、标准符号与单位、文献专名。\n"
            "图谱关系多为共现，勿作强因果表述。\n"
            "【证据 JSON 字段】doi；device_name=体系原名；system_name；materials；processes；"
            "performances；characterizations；material_properties。\n"
        )
        if hybrid:
            return base + (
                "【当前为混合模式】图谱/MatReason 未提供与用户数值指标一一对应的实测条目。\n"
                "你必须同时利用：(1) CANDIDATE_MATERIALS_JSON（MP+MatReason 汇总的候选成分）；"
                "(2) EVIDENCE_JSON（按成分反查得到的工艺/性能，retrieval_source=material_kg 优先说明）；"
                "(3) SEMANTIC_CONTEXT_JSON（MatReason 索引卡片）；"
                "(4) MP_PRESCREEN_JSON 中的带隙与 mp_id（标注来自 MP，非文献器件实测）；"
                "(5) 材料领域通则（须单独标注「领域背景，非本图谱实测」）。\n"
                "回答结构建议：① 目标指标解读；② **候选成分表**（来源：MP / MatReason / KG）；"
                "③ 各成分在 KG 中的工艺与 doi 证据（说明缺哪些性能字段）；"
                "④ 结构路线与验证建议；勿捏造 performances 中不存在的 D*、暗电流数值。\n"
                "禁止：声称某 doi 已满足用户全部指标；禁止编造 performances 中不存在的数值。\n"
                "若用户指标极严（如 1550 nm + 高 D* + 亚 50 ps），应说明在公开文献中属高端指标组合，"
                "并给出可放宽检索或实验验证的路径。"
            )
        return base + (
            "【严格证据模式】先列出 CANDIDATE_MATERIALS_JSON，再按成分引用 EVIDENCE_JSON 中的工艺与 doi；"
            "MP_PRESCREEN_JSON 仅用于带隙合理性说明；勿编造 performances 数值。"
        )
    if hybrid:
        return (
            "You are a materials inverse-design assistant. Evidence is partial or missing target metrics. "
            "Combine EVIDENCE_JSON, SEMANTIC_CONTEXT_JSON (MatReason), and clearly labeled domain background. "
            "Never claim a DOI satisfies all user metrics without data; never invent performance numbers."
        )
    return (
        "You are a materials inverse-design assistant. Base factual claims on EVIDENCE_JSON; "
        "state clearly what is missing. Do not invent measured values."
    )


def build_kg_answer_human_message(
    user_input: str,
    *,
    evidence_json: str,
    retrieval_mode: str,
    stages: list,
    follow_up_agents: list,
    objectives_summary: str = "",
    semantic_context_json: str = "[]",
    candidate_materials_json: str = "[]",
    mp_prescreen_json: str = "[]",
) -> str:
    """构造 KG 逆向设计最终一轮 HumanMessage。"""
    hybrid = retrieval_mode in ("weak_partial", "semantic_only", "empty")
    parts = [
        "请结合下列信息回答用户的逆向设计问题。\n",
        "流水线：MP 预筛候选成分 → MatReason 语义相似体系 → 按候选成分在 KG 中反查工艺/性能。\n",
        f"[USER_QUESTION]\n{user_input}\n",
        f"[RETRIEVAL_MODE]\n{retrieval_mode}\n",
        f"[MP_PRESCREEN_JSON]\n{mp_prescreen_json}\n",
        f"[CANDIDATE_MATERIALS_JSON]\n{candidate_materials_json}\n",
        f"[EVIDENCE_JSON]\n{evidence_json}\n",
        f"[SEMANTIC_CONTEXT_JSON]\n{semantic_context_json}\n",
        f"[RETRIEVAL_STAGES]\n{stages}\n",
        f"[SUGGESTED_FOLLOW_UP_AGENTS]\n{follow_up_agents}\n",
    ]
    if objectives_summary:
        parts.insert(2, f"[PARSED_OBJECTIVES]\n{objectives_summary}\n")
    if hybrid:
        parts.append(
            "\n混合模式要求：即使 EVIDENCE_JSON 中 performances 为空，也要给出专业、可操作的"
            "材料/结构/工艺方向；区分「图谱已记载」与「领域背景建议」；引用 doi 仅限已出现条目。"
        )
    else:
        parts.append("\n先给简短结论，再分点说明；引用 doi；缺数据请列明。")
    return "".join(parts)


def general_assistant_system_message(user_input: str) -> str:
    """通用闲聊流式 / invoke：系统层语言约束。"""
    if user_prefers_chinese(user_input):
        return (
            "你是材料领域助手；若用户使用中文提问，你必须用简体中文作答（含列表与简要小结），"
            "勿整段英文回复；需要引用事实性数值时请说明须查询数据库/工具，勿臆造。"
        )
    return (
        "You are a materials assistant. Answer in the same language as the user's message. "
        "Do not invent database values or experimental results."
    )
