"""OptoMatKG 相关入口（懒加载）。"""

from __future__ import annotations

from typing import Any


def __getattr__(name: str) -> Any:
    if name in ("MatReasonAgent", "MatSciAgent", "OptoMatKGAgent"):
        from .master_agent import MatReasonAgent

        return MatReasonAgent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MatReasonAgent",
    "MatSciAgent",
    "OptoMatKGAgent",
]
