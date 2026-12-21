"""
项目配置：从仓库根目录 `.env` 加载 LLM、Materials Project、Neo4j 等环境变量。

各模块通过 `from config import ...` 读取，请勿在代码中硬编码密钥。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parent
load_dotenv(_ROOT / ".env")


def _clean(value: Optional[str]) -> str:
    if value is None:
        return ""
    return str(value).strip().strip('"').strip("'")


def _env(name: str, default: str = "") -> str:
    raw = os.getenv(name)
    if raw is not None and _clean(raw):
        return _clean(raw)
    return default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return _clean(raw).lower() in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    raw = _env(name, "")
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = _env(name, "")
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


# ---------------------------------------------------------------------------
# LLM（优先 LLM_*，兼容 OPENAI_*）
# ---------------------------------------------------------------------------
LLM_MODEL = _env("LLM_MODEL", _env("OPENAI_MODEL", "gpt-4o-mini"))
LLM_BASE_URL = _env("LLM_BASE_URL", _env("OPENAI_BASE_URL", ""))
LLM_API_KEY = _env("LLM_API_KEY", _env("OPENAI_API_KEY", _env("OPENAI_API", "")))
LLM_TEMPERATURE = _env_float("LLM_TEMPERATURE", 0.0)
LLM_STREAMING = _env_bool("LLM_STREAMING", False)
LLM_PARALLEL_TOOL_CALLS = _env_bool("LLM_PARALLEL_TOOL_CALLS", False)
LLM_MAX_TOKENS = _env_int("LLM_MAX_TOKENS", 4096)
LLM_USE_REQUESTS = _env_bool("LLM_USE_REQUESTS", False)

# ---------------------------------------------------------------------------
# Materials Project / Neo4j
# ---------------------------------------------------------------------------
MP_API = _env("MP_API", "")
NEO4J_URI = _env("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = _env("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = _env("NEO4J_PASSWORD", "")


def _should_use_requests_backend(base_url: str) -> bool:
    if LLM_USE_REQUESTS:
        return True
    low = (base_url or "").lower()
    return "127.0.0.1" in low or "localhost" in low


def get_chat_openai_kwargs(
    *,
    api_key: Optional[str] = None,
    temperature: Optional[float] = None,
    model: Optional[str] = None,
    streaming: Optional[bool] = None,
    max_tokens: Optional[int] = None,
    base_url: Optional[str] = None,
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "model": model or LLM_MODEL,
        "temperature": LLM_TEMPERATURE if temperature is None else temperature,
        "api_key": api_key or LLM_API_KEY,
        "streaming": LLM_STREAMING if streaming is None else streaming,
        "max_tokens": max_tokens or LLM_MAX_TOKENS,
    }
    url = base_url if base_url is not None else LLM_BASE_URL
    if url:
        kwargs["base_url"] = url
    return kwargs


def get_bind_tools_kwargs() -> Dict[str, Any]:
    return {"parallel_tool_calls": bool(LLM_PARALLEL_TOOL_CALLS)}


def get_chat_model(
    *,
    api_key: Optional[str] = None,
    temperature: Optional[float] = None,
    model: Optional[str] = None,
    streaming: Optional[bool] = None,
    max_tokens: Optional[int] = None,
    base_url: Optional[str] = None,
):
    """
    返回 LangChain ChatModel。
    - 远程 OpenAI 兼容 API（如 DeepSeek）：默认 ChatOpenAI
    - 本地 vLLM 等：自动或显式使用 RequestsChatModel（避免多余 stream 字段）
    """
    url = base_url if base_url is not None else LLM_BASE_URL
    temp = LLM_TEMPERATURE if temperature is None else temperature
    mdl = model or LLM_MODEL
    key = api_key or LLM_API_KEY
    stream = LLM_STREAMING if streaming is None else streaming
    mtoks = max_tokens or LLM_MAX_TOKENS

    if _should_use_requests_backend(url):
        from llm.custom_chat_model import RequestsChatModel

        return RequestsChatModel(
            model=mdl,
            temperature=temp,
            streaming=stream,
            base_url=url or "http://127.0.0.1:8000/v1",
            api_key=key or "EMPTY",
            max_tokens=mtoks,
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        **get_chat_openai_kwargs(
            api_key=key,
            temperature=temp,
            model=mdl,
            streaming=stream,
            max_tokens=mtoks,
            base_url=url or None,
        )
    )


def get_openai_client():
    """OpenAI Python SDK 客户端（tools 模块使用）。"""
    from openai import OpenAI

    kwargs: Dict[str, Any] = {}
    if LLM_API_KEY:
        kwargs["api_key"] = LLM_API_KEY
    if LLM_BASE_URL:
        kwargs["base_url"] = LLM_BASE_URL
    return OpenAI(**kwargs)
