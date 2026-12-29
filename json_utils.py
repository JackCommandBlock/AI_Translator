"""LLM 返回 JSON 的统一容错解析。"""
from __future__ import annotations

import json
import re
from typing import Any


_JSON_ESCAPE_CHARS = set('"\\/bfnrtu')


def _repair_json_escapes(text: str) -> str:
    """修复模型原样写出的非法 JSON 转义（典型如 ``\\N``）。"""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        j = i
        while j < n and text[j] == "\\":
            j += 1
        run = j - i
        nxt = text[j] if j < n else ""
        if nxt in _JSON_ESCAPE_CHARS:
            out.append(text[i : j + 1])
        else:
            out.append("\\" * (run + 1) if run % 2 == 1 else "\\" * run)
            out.append(nxt)
        i = j + 1
    return "".join(out)


def _remove_json_soft_wraps(text: str) -> str:
    """移除模型在 JSON 记号内部或字符串中插入的软换行。"""
    out: list[str] = []
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                out.append(ch)
                escaped = False
            elif ch == "\\":
                out.append(ch)
                escaped = True
            elif ch in "\r\n\t":
                continue
            else:
                out.append(ch)
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
        elif not ch.isspace():
            out.append(ch)
    return "".join(out)


def _candidate_json_fragments(text: str) -> list[str]:
    """返回完整文本及其中可能的最外层数组/对象。"""
    candidates = [text]
    candidates.extend(re.findall(r"\[.*\]", text, re.DOTALL))
    candidates.extend(re.findall(r"\{.*\}", text, re.DOTALL))
    return list(dict.fromkeys(candidates))


def _strip_trailing_commas(text: str) -> str:
    return re.sub(r",\s*([\]}])", r"\1", text)


def parse_json_response(text: str, label: str = "LLM 输出") -> Any:
    """解析常见非严格 JSON，失败时抛出带上下文前缀的 ValueError。"""
    raw = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    variants = (cleaned, _remove_json_soft_wraps(cleaned))
    tried: set[str] = set()
    for variant in variants:
        for escaped in (variant, _repair_json_escapes(variant)):
            for fragment in _candidate_json_fragments(escaped):
                for cand in (fragment, _strip_trailing_commas(fragment)):
                    if cand in tried:
                        continue
                    tried.add(cand)
                    try:
                        return json.loads(cand)
                    except json.JSONDecodeError:
                        continue
    raise ValueError(f"{label}无法解析为 JSON: {raw[:300]!r}")
