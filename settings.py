"""New fields shared by the template and pre-refactor config.py installations."""
from dataclasses import dataclass, fields
import json
from pathlib import Path


@dataclass
class VisualConfig:
    ocr_backend: str = "local"
    ocr_preset: str = "balanced"
    ocr_device: str = "auto"
    ocr_model_dir: str = "models/ocr"
    ocr_det_threshold: float = .45
    ocr_review_threshold: float = .85
    ocr_backup: bool = True
    track_iou: float = .30
    track_hue: float = 22.
    track_shift: int = 4
    enable_multiline: bool = True
    enable_color_correction: bool = True
    color_min_confidence: float = .65
    color_template_style: str = "未定义#正文#1"
    enable_positioning: bool = True
    positioning_gap: float = .012
    positioning_center_tolerance: float = .20
    positioning_x_tolerance: float = .05
    positioning_row_tolerance: float = .05
    force_positioning: bool = False


def upgrade(cfg, path=None):
    overrides = {}
    if path:
        raw = Path(path).read_text(encoding="utf-8-sig")
        try:
            overrides = json.loads(raw)
        except json.JSONDecodeError:
            overrides = dict(line.strip().split("=", 1) for line in raw.splitlines()
                             if "=" in line and not line.lstrip().startswith("#"))
        overrides = {k.strip(): str(v).strip() for k, v in overrides.items()}
    for f in fields(VisualConfig):
        if f.name in overrides:
            value = overrides[f.name]
            if isinstance(f.default, bool):
                value = value.lower() in ("true", "1", "on", "yes")
            setattr(cfg, f.name, type(f.default)(value))
        elif not hasattr(cfg, f.name):
            setattr(cfg, f.name, f.default)
    if cfg.ocr_backend in ("auto", "easyocr", "rapidocr", "tesseract", "windows"):
        cfg.ocr_backend = "local"
    if cfg.ocr_backend not in ("local", "llm"):
        raise ValueError("ocr_backend 仅支持 local 或 llm")
    return cfg
