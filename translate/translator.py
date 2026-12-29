"""大模型翻译客户端，调用方式参考 gemini_example.py。"""
from __future__ import annotations

import logging
import time
from typing import Any

from json_utils import parse_json_response

from .client import build_client, chat_completion


logger = logging.getLogger("pipeline.translate")


def _extract_json(text: str) -> Any:
    """从模型输出中稳健地解析 JSON。"""
    return parse_json_response(text, label="模型输出")


class Translator:
    def __init__(self, config):
        self.config = config
        self.client = build_client(config)
        self.model = config.model
        self.temperature = config.llm_temperature

    def chat(self, messages: list[dict], temperature: float | None = None) -> str:
        resp = chat_completion(
            self.client,
            model=self.model,
            messages=messages,
            temperature=self.temperature if temperature is None else temperature,
        )
        return resp.choices[0].message.content or ""

    def chat_json(self, messages: list[dict], temperature: float | None = None) -> Any:
        base_temperature = self.temperature if temperature is None else temperature
        current_messages = messages
        for attempt in range(2):
            content = self.chat(
                current_messages,
                temperature=min(base_temperature, 0.1) if attempt else base_temperature,
            )
            try:
                return _extract_json(content)
            except ValueError as exc:
                logger.warning("LLM JSON 解析失败，第 %d 次尝试：%s", attempt + 1, exc)
                logger.debug("LLM JSON 原始响应：%r", content)
                if attempt:
                    raise
                current_messages = [dict(message) for message in messages]
                notice = (
                    "\n\n上一次响应无法解析为 JSON。请重新输出完整、合法的紧凑 JSON，"
                    "不得在键名、字符串、数字或类型单词中插入换行；"
                    "文本中的反斜杠必须按 JSON 规则转义。"
                )
                last = current_messages[-1] if current_messages else None
                if last and last.get("role") == "user" and isinstance(last.get("content"), str):
                    last["content"] += notice
                else:
                    current_messages.append({"role": "user", "content": notice.strip()})

    def _request_batch(
        self,
        chunk: list[dict],
        prompt_fn,
        ctx_by_id: dict[int, dict],
    ) -> dict[int, str]:
        ids = [e["id"] for e in chunk]
        lo, hi = min(ids), max(ids)
        focused = [ctx_by_id[k] for k in sorted(ctx_by_id) if lo - 3 <= k <= hi + 3]
        user = prompt_fn(chunk, focused)
        messages = [
            {
                "role": "system",
                "content": (
                    "你是专业的字幕处理助手，只输出要求的 JSON。"
                    "JSON 必须完整、紧凑且合法，不要在记号或字符串中插入未转义换行。"
                ),
            },
            {"role": "user", "content": user},
        ]
        data = self.chat_json(messages)
        if isinstance(data, dict):
            data = data.get("items") or data.get("results") or [data]
        if not isinstance(data, list):
            raise ValueError("模型未返回 JSON 数组")
        parsed: dict[int, str] = {}
        for item in data:
            if not isinstance(item, dict) or "id" not in item:
                continue
            try:
                item_id = int(item["id"])
            except (TypeError, ValueError):
                continue
            parsed[item_id] = str(item.get("text") or item.get("translation") or "")
        missing = [item_id for item_id in ids if item_id not in parsed]
        if missing:
            raise ValueError(f"模型返回缺少条目: {missing}")
        return parsed

    def _request_batch_with_split(
        self,
        chunk: list[dict],
        prompt_fn,
        ctx_by_id: dict[int, dict],
    ) -> dict[int, str]:
        """解析失败时递归拆分批次，避免一个坏响应清空全部译文。"""
        try:
            return self._request_batch(chunk, prompt_fn, ctx_by_id)
        except ValueError as exc:
            if len(chunk) <= 1:
                logger.error("单条 LLM 响应仍无法解析，跳过 id=%s：%s", chunk[0]["id"], exc)
                return {}
            mid = len(chunk) // 2
            logger.warning(
                "批次仍无法解析，拆分为 %d/%d 条后重试：%s",
                mid,
                len(chunk) - mid,
                exc,
            )
            result = self._request_batch_with_split(chunk[:mid], prompt_fn, ctx_by_id)
            result.update(
                self._request_batch_with_split(chunk[mid:], prompt_fn, ctx_by_id)
            )
            return result

    def _batch(self, entries: list[dict], prompt_fn, context: list[dict]) -> dict[int, str]:
        """通用批量处理：按 batch_size 切分，返回 {id: text}。"""
        result: dict[int, str] = {}
        bs = self.config.batch_size
        ctx_by_id = {c["id"]: c for c in context} if context else {}
        for i in range(0, len(entries), bs):
            chunk = entries[i : i + bs]
            logger.info(
                "批量处理第 %d/%d 批，条数 %d",
                i // bs + 1,
                (len(entries) + bs - 1) // bs,
                len(chunk),
            )
            ids = [e["id"] for e in chunk]
            try:
                parsed = self._request_batch_with_split(chunk, prompt_fn, ctx_by_id)
            except Exception:
                logger.exception("批量处理失败，批次条目 %s", ids)
                raise
            result.update(parsed)
            time.sleep(0.2)
        return result

    def translate(self, entries, context) -> dict[int, str]:
        from .prompt import translation_user_prompt
        from .glossary import load_glossary

        logger.info("开始翻译，待翻译条目 %d", len(entries))
        if hasattr(self.config, "glossary_file"):
            glossary_path = self.config.glossary_file()
        else:
            glossary_path = self.config.glossary_path
        glossary = load_glossary(glossary_path)

        def prompt_fn(chunk, ctx):
            return translation_user_prompt(
                self.config.source_lang, self.config.target_lang, chunk, glossary, ctx
            )

        # 按内容类型分组，同类型内取时间相邻事件做上下文，避免标题与台词混在同一窗口
        groups: dict[str, list] = {}
        for e in entries:
            groups.setdefault(e.get("type", "dialogue"), []).append(e)

        result: dict[int, str] = {}
        for typ, group in groups.items():
            logger.info("翻译类型 %s：%d 条", typ, len(group))
            typed_context = [c for c in context if c.get("type", "dialogue") == typ]
            result.update(self._batch(group, prompt_fn, typed_context))
        logger.info("翻译完成，成功 %d/%d 条", len(result), len(entries))
        return result

    def correct(self, entries, context) -> dict[int, str]:
        from .prompt import correction_user_prompt

        logger.info("开始原文纠错，条目 %d", len(entries))

        def prompt_fn(chunk, ctx):
            return correction_user_prompt(self.config.source_lang, chunk, ctx)

        result = self._batch(entries, prompt_fn, context)
        logger.info("原文纠错完成，成功 %d/%d 条", len(result), len(entries))
        return result

    def resolve_conflict(self, ocr_text: str, asr_text: str, context) -> str:
        from .prompt import conflict_user_prompt

        user = conflict_user_prompt(self.config.source_lang, ocr_text, asr_text, context)
        messages = [
            {"role": "system", "content": "你是字幕原文校正助手，只输出原文。"},
            {"role": "user", "content": user},
        ]
        return self.chat(messages).strip()

    def compress(self, text: str, max_chars: int) -> str:
        from .prompt import compress_user_prompt

        user = compress_user_prompt(self.config.target_lang, text, max_chars)
        messages = [
            {"role": "system", "content": "你是字幕压缩助手，只输出压缩后的字幕。"},
            {"role": "user", "content": user},
        ]
        return self.chat(messages).strip()
