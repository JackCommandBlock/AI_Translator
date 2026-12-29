"""仅用于显式选择的远程 OCR。"""
from __future__ import annotations

import base64
import logging
from dataclasses import dataclass

import cv2
import numpy as np

from json_utils import parse_json_response
from translate.client import chat_completion




logger = logging.getLogger("pipeline.ocr.scene_text")

VALID_TYPES = ("dialogue", "title", "note", "sign", "lyrics", "profile", "sfx", "narration", "unknown")

_TYPE_ALIASES = {
    "dialog": "dialogue",
    "dialogues": "dialogue",
    "subtitle": "dialogue",
    "speech": "dialogue",
    "caption": "dialogue",
    "person": "title",
    "name": "title",
    "place": "title",
    "annotation": "note",
    "parenthetical": "note",
    "poster": "sign",
    "screen": "sign",
    "board": "sign",
    "song": "lyrics",
    "singing": "lyrics",
}


@dataclass
class TextBlock:
    text: str
    type: str = "unknown"      # dialogue|title|note|sign|lyrics|unknown
    region_hint: str = ""      # 仅作弱提示，不参与决策
    confidence: float | None = None
    box: object | None = None  # 归一化矩形，或 None


def normalize_type(value: str | None) -> str:
    v = (value or "").strip().lower()
    if v in VALID_TYPES:
        return v
    return _TYPE_ALIASES.get(v, "unknown")


def _to_confidence(value) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f < 0.0 or f > 1.0:
        return None
    return f


def resize_long_edge(image: np.ndarray, long_edge: int = 1280) -> np.ndarray:
    h, w = image.shape[:2]
    scale = long_edge / max(h, w)
    if scale >= 1.0:
        return image
    return cv2.resize(
        image,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def _to_png_b64(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("图像编码失败")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _parse_json(text: str):
    return parse_json_response(text)


SCENE_TEXT_PROMPT = (
    "识别这张视频画面中的【所有】文字，不要只识别底部字幕。"
    "每条独立文字单独输出一条。对每条文字判断类型："
    "dialogue(对白/旁白)、title(标题/人名/地名)、note(括号或补充说明)、"
    "sign(画面内招牌/海报/屏幕等场景文字)、lyrics(歌词)。"
    "box 为该文字的归一化包围盒（0~1，左上右下 x1,y1,x2,y2）。"
    "只输出一个合法的 JSON 数组，不要输出任何解释、注释或尾随逗号。"
    '格式示例：[{"i":0,"text":"你好","type":"dialogue","box":[0,0,1,0.2]}]。'
    " JSON 必须紧凑，不得在键名、字符串、数字或类型单词中间插入换行；"
    " 多行文字只能写成 \\\\N。"
)


def parse_blocks(payload) -> list[TextBlock]:
    data = payload
    if isinstance(data, str):
        data = _parse_json(data)
    if isinstance(data, dict):
        data = data.get("items") or data.get("results") or data.get("blocks") or [data]
    if not isinstance(data, list):
        return []
    blocks: list[TextBlock] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        blocks.append(
            TextBlock(
                text=text,
                type=normalize_type(item.get("type")),
                region_hint=str(item.get("region") or item.get("region_hint") or ""),
                confidence=_to_confidence(item.get("confidence")),
                box=_parse_box(item.get("box")),
            )
        )
    return blocks


def _parse_box(value):
    """把 LLM 返回的 [x1,y1,x2,y2]（0~1）解析为普通浮点列表，非法时返回 None。"""
    if not value:
        return None
    try:
        box = [float(v) for v in value]
    except (TypeError, ValueError):
        return None
    if len(box) != 4:
        return None
    return box


class SceneTextOCR:
    """全帧多文本 OCR：把整帧交给视觉模型，返回画面中所有文字块及其类型。"""

    def __init__(self, client, model: str, source_lang: str = "ja", temperature: float = 0.2):
        self.client = client
        self.model = model
        self.source_lang = source_lang
        self.temperature = temperature

    def recognize(self, frame: np.ndarray) -> list[TextBlock]:
        img = resize_long_edge(frame, 1280)
        b64 = _to_png_b64(img)
        prompt = SCENE_TEXT_PROMPT
        if self.source_lang:
            prompt += f"\n视频语言：{self.source_lang}。"
        for attempt in range(2):
            request_prompt = prompt
            if attempt:
                request_prompt += (
                    "\n上一次响应不是合法 JSON。请重新识别，只返回一行紧凑 JSON 数组，"
                    "不要在键名、字符串、数字或类型单词中插入任何换行。"
                )
            resp = chat_completion(
                self.client,
                model=self.model,
                temperature=min(self.temperature, 0.1) if attempt else self.temperature,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": request_prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64}"},
                            },
                        ],
                    }
                ],
            )
            content = resp.choices[0].message.content or ""
            try:
                blocks = parse_blocks(content)
                break
            except ValueError as exc:
                logger.warning("全帧 OCR JSON 解析失败，第 %d 次尝试：%s", attempt + 1, exc)
                logger.debug("全帧 OCR 原始响应：%r", content)
                if attempt:
                    raise
        return blocks
