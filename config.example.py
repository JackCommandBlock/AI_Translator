"""全局配置模板。

首次运行时会自动把本文件复制为 config.py（config.py 已加入 .gitignore，
不会被提交）。请复制后按需修改其中的路径与 API Key。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from settings import VisualConfig


@dataclass
class Config(VisualConfig):
    # 输入 / 输出
    video_path: str = "sample.mp4"
    ass_path: str = "sample.ass"
    output_path: str = "translated.ass"
    work_dir: str = "work"

    # 日志
    log_dir: str = "logs"
    log_file: str = "pipeline.log"
    log_level: str = "INFO"
    log_console: bool = True

    # 语言
    source_lang: str = "ja"
    target_lang: str = "zh-CN"

    # 大模型
    api_base_url: str = "" # 请填写你的 BASE url
    api_key: str = ""  # 请填写你的 API Key
    model: str = "" # 你的模型名称
    llm_temperature: float = 0.2

    # 模块开关
    enable_ocr: bool = True
    enable_asr: bool = True
    enable_translate: bool = True
    enable_review: bool = True
    enable_positioning: bool = True      # 自动定位字幕，False 保留原位置
    enable_color_correction: bool = True  # 同时纠正字芯和描边颜色，False 保留原样式和颜色标签
    force_refresh: bool = False

    # 字幕定位参数
    positioning_center_tolerance: float = .15  # 距画面中心的最大水平偏差，占画宽的比例
    positioning_x_tolerance: float = .01      # 同行横坐标复用范围，占画宽的比例
    positioning_row_tolerance: float = .01    # 纵坐标复用范围，占画高的比例

    # 语音识别设置
    asr_backend: str = "auto"      # auto | faster_whisper | whisper | none
    asr_model_size: str = "small"  # tiny/base/small/medium/large-v3
    asr_device: str = "auto"       # auto / cpu / cuda

    # 阈值
    ocr_confidence_threshold: float = 0.6
    asr_confidence_threshold: float = 0.5

    # 翻译
    batch_size: int = 20
    max_chars_per_line: int = 42
    max_lines: int = 2
    glossary_path: str = "glossary.json"
    glossary_dir: str = "glossaries"   # 多译名表目录；仅 glossary_name 非空时使用
    glossary_name: str = ""            # 从 glossary_dir 中选择译名表，如 "parako" -> glossaries/parako.json；留空则使用 glossary_path

    # 其他
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    extra: dict = field(default_factory=dict)

    @staticmethod
    def load(path: str | None = None) -> "Config":
        cfg = Config()
        if path and Path(path).exists():
            import json
            raw = Path(path).read_text(encoding="utf-8")
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                data = {}
                for line in raw.splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    data[k.strip()] = v.strip()
            for k, v in data.items():
                if hasattr(cfg, k):
                    cur = getattr(cfg, k)
                    if isinstance(cur, bool):
                        setattr(cfg, k, str(v).lower() in ("1", "true", "yes", "on"))
                    elif isinstance(cur, int):
                        setattr(cfg, k, int(v))
                    elif isinstance(cur, float):
                        setattr(cfg, k, float(v))
                    else:
                        setattr(cfg, k, v)
        env_key = os.environ.get("AI_TRANSLATOR_API_KEY")
        if env_key:
            cfg.api_key = env_key
        return cfg

    def resolve(self, path: str) -> Path:
        return Path(path)

    def glossary_file(self) -> Path:
        """返回实际生效的术语表文件路径。

        优先使用 ``glossary_name`` 在 ``glossary_dir`` 下按名称查找；
        未指定时回退到 ``glossary_path``。
        """
        name = getattr(self, "glossary_name", "")
        if name:
            if not name.endswith(".json"):
                name += ".json"
            return Path(getattr(self, "glossary_dir", "glossaries")) / name
        return Path(getattr(self, "glossary_path", "glossary.json"))

