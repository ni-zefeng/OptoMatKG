"""
自定义 LangChain ChatModel，底层用 requests 直接调用 OpenAI-compatible 接口。

解决问题：openai Python 库（v2.x）会在请求体里自动注入 stream_options / logprobs
等额外字段，某些 vLLM + gpt-oss reasoning parser 组合碰到这些字段会返回 502。
用 requests 手动控制请求体，只发必要字段，完全绕过该问题。

支持 bind_tools（工具绑定 + 工具调用响应解析），可与 AgentExecutor 正常工作。
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union

import requests
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MAX_TOKENS,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_STREAMING,
)


def _to_openai_messages(messages: List[BaseMessage]) -> list[dict]:
    result = []
    for m in messages:
        if isinstance(m, SystemMessage):
            role = "system"
        elif isinstance(m, HumanMessage):
            role = "user"
        elif isinstance(m, AIMessage):
            role = "assistant"
        else:
            role = "user"

        # AIMessage 可能带 tool_calls，需要原样传回给模型
        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            msg: dict = {"role": role}
            content = m.content if isinstance(m.content, str) else (str(m.content) if m.content else None)
            if content:
                msg["content"] = content
            tool_calls_openai = []
            for tc in m.tool_calls:
                tool_calls_openai.append({
                    "id": tc.get("id", ""),
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": json.dumps(tc.get("args", {}), ensure_ascii=False),
                    },
                })
            msg["tool_calls"] = tool_calls_openai
            result.append(msg)
            continue

        # ToolMessage（工具调用结果）
        from langchain_core.messages import ToolMessage
        if isinstance(m, ToolMessage):
            result.append({
                "role": "tool",
                "tool_call_id": getattr(m, "tool_call_id", ""),
                "content": m.content if isinstance(m.content, str) else str(m.content),
            })
            continue

        content = m.content if isinstance(m.content, str) else str(m.content)
        result.append({"role": role, "content": content})
    return result


def _parse_tool_calls(raw_tool_calls: list) -> list:
    """把 OpenAI 格式 tool_calls 转成 LangChain ToolCall dict 列表。"""
    result = []
    for tc in raw_tool_calls:
        fn = tc.get("function", {})
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
        result.append({
            "name": fn.get("name", ""),
            "args": args,
            "id": tc.get("id", ""),
            "type": "tool_call",
        })
    return result


class RequestsChatModel(BaseChatModel):
    """
    用 requests 直接调 OpenAI-compatible /v1/chat/completions，
    只发精简字段，不携带 openai 库自动注入的额外参数。
    支持 bind_tools / tool_calls 响应解析，可与 AgentExecutor 一起使用。
    """

    model: str = LLM_MODEL
    temperature: float = LLM_TEMPERATURE
    streaming: bool = LLM_STREAMING
    base_url: str = LLM_BASE_URL or "http://127.0.0.1:8000/v1"
    api_key: str = LLM_API_KEY or "EMPTY"
    timeout: int = 120
    max_tokens: int = LLM_MAX_TOKENS

    @property
    def _llm_type(self) -> str:
        return "requests-chat-model"

    def _build_headers(self) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key and self.api_key.upper() != "EMPTY":
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _endpoint(self) -> str:
        base = self.base_url.rstrip("/")
        if base.endswith("/v1"):
            return f"{base}/chat/completions"
        return f"{base}/v1/chat/completions"

    def _build_payload(
        self,
        messages: List[BaseMessage],
        stream: bool = False,
        tools: Optional[list] = None,
    ) -> dict:
        payload: dict = {
            "model": self.model,
            "messages": _to_openai_messages(messages),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": stream,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        return payload

    # ------------------------------------------------------------------ #
    # bind_tools：把 LangChain tools 转成 OpenAI function schema 并绑定    #
    # ------------------------------------------------------------------ #
    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: Optional[Union[str, dict]] = None,
        **kwargs: Any,
    ) -> Any:
        from langchain_core.utils.function_calling import convert_to_openai_tool
        formatted: list = []
        for t in tools:
            try:
                formatted.append(convert_to_openai_tool(t))
            except Exception:
                pass
        return self.bind(tools=formatted, **kwargs)

    # ------------------------------------------------------------------ #
    # _generate                                                            #
    # ------------------------------------------------------------------ #
    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        bound_tools = kwargs.get("tools") or []
        payload = self._build_payload(messages, stream=False, tools=bound_tools or None)
        if stop:
            payload["stop"] = stop

        resp = requests.post(
            self._endpoint(),
            headers=self._build_headers(),
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]
        msg_data = choice.get("message", {})
        content: str = msg_data.get("content") or ""
        raw_tool_calls = msg_data.get("tool_calls") or []

        if raw_tool_calls:
            lc_tool_calls = _parse_tool_calls(raw_tool_calls)
            ai_msg = AIMessage(content=content, tool_calls=lc_tool_calls)
        else:
            ai_msg = AIMessage(content=content)

        return ChatResult(generations=[ChatGeneration(message=ai_msg)])

    # ------------------------------------------------------------------ #
    # _stream（流式，非必须但保留）                                         #
    # ------------------------------------------------------------------ #
    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        bound_tools = kwargs.get("tools") or []
        payload = self._build_payload(messages, stream=True, tools=bound_tools or None)
        if stop:
            payload["stop"] = stop

        with requests.post(
            self._endpoint(),
            headers=self._build_headers(),
            json=payload,
            timeout=self.timeout,
            stream=True,
        ) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines():
                if not raw_line:
                    continue
                line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
                if line.startswith("data:"):
                    line = line[len("data:"):].strip()
                if line == "[DONE]":
                    break
                try:
                    chunk_data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                choice = chunk_data.get("choices", [{}])[0]
                delta = choice.get("delta", {}) or {}
                content = delta.get("content") or ""
                # 部分 OpenAI 兼容服务把正文放在 reasoning_content
                if not content:
                    content = delta.get("reasoning_content") or ""
                if not content:
                    msg = choice.get("message") or {}
                    content = msg.get("content") or ""
                if content:
                    chunk = ChatGenerationChunk(message=AIMessageChunk(content=content))
                    if run_manager:
                        run_manager.on_llm_new_token(content, chunk=chunk)
                    yield chunk
