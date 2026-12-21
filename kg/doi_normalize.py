"""Crossref DOI normalization for kg_dataset filename stems."""

from __future__ import annotations

# kg_dataset 文件名 = DOI 去掉首个 "/"（文件系统不能含 /）。导入时按前缀表还原。
_DOI_REGISTRANT_PREFIXES: tuple[str, ...] = (
    "10.1002",  # Wiley
    "10.1007",  # Springer
    "10.1016",  # Elsevier
    "10.1021",  # ACS
    "10.1038",  # Nature
    "10.1039",  # RSC
    "10.1063",  # AIP
    "10.1080",  # Taylor & Francis
    "10.1088",  # IOP
    "10.1109",  # IEEE
    "10.1116",  # AVS / JVST
    "10.1149",  # ECS
    "10.1364",  # Optica
    "10.1557",  # MRS
    "10.7567",  # JSAP
)


def normalize_study_doi(raw: str) -> str:
    """
    将 study 标识转为标准 DOI（含 /）。

    - 已是 ``10.xxxx/suffix`` 则原样返回（去掉可选 ``doi:`` 前缀）
    - 无 ``/`` 时视为文件名 stem，按常见 registrant 前缀还原
    """
    s = (raw or "").strip()
    if not s:
        return s
    if s.lower().startswith("doi:"):
        s = s[4:].strip()
    if "/" in s:
        prefix, suffix = s.split("/", 1)
        return f"{prefix.strip()}/{suffix.strip()}"

    if not s.startswith("10."):
        return s

    for prefix in sorted(_DOI_REGISTRANT_PREFIXES, key=len, reverse=True):
        if s.startswith(prefix) and len(s) > len(prefix):
            return f"{prefix}/{s[len(prefix):]}"

    body = s[3:]  # after "10."
    if len(body) > 4:
        return f"10.{body[:4]}/{body[4:]}"
    return s
