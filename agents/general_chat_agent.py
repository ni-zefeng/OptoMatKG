from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from config import LLM_API_KEY, get_chat_model
from agents.reply_language import general_assistant_system_message


class GeneralChatAgent:
    """通用对话兜底 Agent：用于闲聊、能力说明、非工具类问题。"""

    def __init__(self, api_key=LLM_API_KEY, verbose=True):
        self.chat_history = []
        self.llm = get_chat_model(api_key=api_key, temperature=0.2)
        self.verbose = verbose

    def get_tools(self):
        return []

    def get_tools_info(self):
        return {"GeneralChatAgent": self.__doc__ or ""}

    def _update_chat_history(self, user_input: str, agent_output: str):
        self.chat_history.extend(
            [
                HumanMessage(content=user_input),
                AIMessage(content=agent_output),
            ]
        )

    def invoke(self, user_input):
        if isinstance(user_input, dict):
            user_text = user_input.get("input", "")
        else:
            user_text = user_input
        user_text = user_text if isinstance(user_text, str) else str(user_text)

        # System + User：便于模型遵守输出语言
        messages = [
            SystemMessage(content=general_assistant_system_message(user_text)),
            *self.chat_history,
            HumanMessage(content=user_text),
        ]
        resp = self.llm.invoke(messages)
        text = resp.content if isinstance(resp.content, str) else str(resp.content)
        self._update_chat_history(user_text, text)
        return text

