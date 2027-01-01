"""AI 字幕翻译流水线入口。

用法：
    python main.py                    # 使用 config.py 中的默认配置
    python main.py --ass sample.ass --video sample.mp4 --out translated.ass
    python main.py --no-asr           # 关闭语音识别
    python main.py --refresh          # 忽略缓存，重新提取
"""
from __future__ import annotations

import argparse
import logging
import re
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

from settings import upgrade
from stage_cache import Cache, signature, fingerprint, write

from logging_utils import setup_logging

_BASE_DIR = Path(__file__).resolve().parent
_CONFIG_PATH = _BASE_DIR / "config.py"
_CONFIG_TEMPLATE = _BASE_DIR / "config.example.py"

if not _CONFIG_PATH.exists():
    if _CONFIG_TEMPLATE.exists():
        shutil.copyfile(_CONFIG_TEMPLATE, _CONFIG_PATH)
        print(f"[pipeline] 未找到 config.py，已从 {_CONFIG_TEMPLATE.name} 创建，请按需修改")
    else:
        raise SystemExit(
            "缺少 config.py 且没有 config.example.py 模板，无法启动。"
        )

from config import Config


_PIPELINE_LOGGER = logging.getLogger("pipeline")

def log(msg: str, *args) -> None:
    _PIPELINE_LOGGER.info(msg, *args)


def _resolve_dialogue_original(
    cfg, ev, ocr_text, ocr_conf, asr_text, asr_conf, translator
) -> dict:
    """台词原文判定：OCR 优先，冲突交 LLM 裁决，OCR 失败回退 ASR。"""
    record = {"text": "", "source": "none", "confidence": None, "conflict": False}
    if ocr_text and (ocr_conf is not None and ocr_conf >= cfg.ocr_confidence_threshold):
        record.update(text=ocr_text, source="ocr", confidence=ocr_conf)
    elif ocr_text and asr_text:
        if _norm(ocr_text) == _norm(asr_text):
            record.update(text=ocr_text, source="ocr+asr", confidence=ocr_conf)
        else:
            record["conflict"] = True
            if translator is not None:
                try:
                    chosen = translator.resolve_conflict(ocr_text, asr_text, [])
                    if chosen.strip():
                        record.update(text=chosen.strip(), source="ocr+asr", confidence=ocr_conf)
                    else:
                        record.update(text=ocr_text, source="ocr", confidence=ocr_conf)
                except Exception as exc:
                    _PIPELINE_LOGGER.exception("事件 %s 冲突消解失败，暂用 OCR：%s", ev.id, exc)
                    record.update(text=ocr_text, source="ocr", confidence=ocr_conf)
            else:
                record.update(text=ocr_text, source="ocr", confidence=ocr_conf)
    elif ocr_text:
        record.update(text=ocr_text, source="ocr", confidence=ocr_conf)
    elif asr_text:
        record.update(text=asr_text, source="asr", confidence=asr_conf)
    return record


def _norm(text: str) -> str:
    return "".join(text.split()).lower()


def correct_originals(cfg: Config, ass, originals: dict[int, dict], translator) -> dict[int, dict]:
    """用大模型对 OCR/ASR 原文纠错（原地修改 originals 的 text）。"""
    entries = []
    for ev in ass.events:
        rec = originals[ev.id]
        if rec.get("text") and rec.get("source") in ("ocr", "asr", "ocr+asr"):
            entries.append({"id": ev.id, "name": ev.name, "text": rec["text"]})
    if not entries:
        return originals
    log(f"原文纠错 {len(entries)} 条…")
    context = _build_context(ass, originals)
    try:
        corrected = translator.correct(entries, context)
    except Exception as exc:
        _PIPELINE_LOGGER.exception("原文纠错失败，跳过：%s", exc)
        return originals
    for ev_id, text in corrected.items():
        if text.strip() and ev_id in originals and originals[ev_id]["source"] in ("ocr", "asr", "ocr+asr"):
            originals[ev_id]["text"] = text.strip()
    return originals


def translate_events(cfg: Config, ass, originals: dict[int, dict], translator) -> dict[int, str]:
    entries = []
    for ev in ass.events:
        rec = originals[ev.id]
        if rec.get("text"):
            entries.append(
                {
                    "id": ev.id,
                    "name": ev.name,
                    "text": rec["text"],
                    "type": rec.get("type", "dialogue"),
                }
            )
    if not entries:
        return {}
    log(f"批量翻译 {len(entries)} 条…")
    context = _build_context(ass, originals)
    return translator.translate(entries, context)


def _build_context(
    ass, originals: dict[int, dict], window: int = 3, type_filter=None
) -> list[dict]:
    ctx = []
    for ev in ass.events:
        rec = originals.get(ev.id, {})
        typ = rec.get("type", "dialogue")
        if type_filter is not None and typ != type_filter:
            continue
        ctx.append(
            {"id": ev.id, "name": ev.name, "text": rec.get("text", ""), "type": typ}
        )
    return ctx


def length_check_and_compress(cfg: Config, ass, translations: dict[int, str], translator) -> dict[int, str]:
    from ass.tags import clean_tags

    out = dict(translations)
    for ev in ass.events:
        text = out.get(ev.id, "")
        if not text.strip():
            continue
        clean = clean_tags(text)
        lines = clean.split("\u23ce")
        if any(len(line) > cfg.max_chars_per_line * 1.5 for line in lines):
            log(f"事件 {ev.id} 译文过长，尝试压缩…")
            try:
                merged = "".join(lines)
                out[ev.id] = translator.compress(merged, cfg.max_chars_per_line * 2)
            except Exception as exc:
                _PIPELINE_LOGGER.exception("事件 %s 压缩失败：%s", ev.id, exc)
    return out


def determine_originals(cfg, ass, matched, asr, translator):
    from align.postprocess import hint
    from ass.tags import extract_translatable, tokenize

    records = {}
    for e in ass.events:
        m, a = matched.get(e.id, {}), asr.get(e.id, {})
        kind = m.get("content_type", hint(e))
        ocr, speech = m.get("text", ""), a.get("text", "")
        manual = extract_translatable(tokenize(e.text))
        rec = dict(type=kind, text="", source="none", conflict=False, confidence=None,
                   ocr_text=ocr, asr_text=speech, ass_style=e.style)
        if e.effect or re.search(r"\\(?:p[1-9]|[kK])", e.text):
            rec["source"] = "protected"
        elif manual.strip(" ⏎"):
            rec.update(text=manual, source="ass")
        elif kind in ("unknown", "dialogue", "narration"):
            rec.update(_resolve_dialogue_original(cfg, e, ocr, m.get("confidence"),
                                                  speech, a.get("confidence"), translator))
        elif ocr:
            rec.update(text=ocr, confidence=m["confidence"], source="ocr")
        rec["text"] = rec["text"].replace(r"\N", "⏎")
        records[e.id] = rec
    return records


def _language(cfg, ass, cache, matched, asr):
    glossary = cfg.glossary_file() if hasattr(cfg, "glossary_file") else cfg.glossary_path
    key = signature(cache.video, [(e.name, e.style, e.effect, e.text) for e in ass.events],
                    matched, asr, cfg.enable_translate, cfg.model, cfg.api_base_url,
                    cfg.llm_temperature, cfg.ocr_confidence_threshold, cfg.source_lang,
                    cfg.target_lang, cfg.max_chars_per_line, cfg.max_lines, cfg.batch_size,
                    fingerprint(glossary), code=["main.py", "translate/translator.py",
                    "translate/prompt.py", "translate/glossary.py", "ass/tags.py"])
    data = cache.load("language", key, "original", "original_corrected", "translated")
    if data:
        return tuple({int(i): v for i, v in group.items()} for group in data[1:])
    translator = None
    if cfg.enable_translate:
        from translate.translator import Translator
        translator = Translator(cfg)
    original = determine_originals(cfg, ass, matched, asr, translator)
    corrected = {i: dict(v) for i, v in original.items()}
    if translator:
        correct_originals(cfg, ass, corrected, translator)
        try:
            texts = translate_events(cfg, ass, corrected, translator)
            texts = length_check_and_compress(cfg, ass, texts, translator)
        except Exception:
            _PIPELINE_LOGGER.exception("翻译失败，保留已有正文并标记空事件，下次重试")
            write(cache.root/"original.json", original)
            write(cache.root/"original_corrected.json", corrected)
            write(cache.root/"translated.json", {})
            (cache.root/"language.signature").unlink(missing_ok=True)
            return corrected, {}
    else:
        texts = {i: v["text"] for i, v in corrected.items()}
    cache.save("language", key, original=original, original_corrected=corrected, translated=texts)
    return corrected, texts


def build_pipeline(cfg: Config):
    from align.postprocess import classify
    from align.text_timeline import match_events_to_tracks
    from asr.pipeline import run_asr
    from ass import parse_ass, parse_styles, write_ass
    from color.calibration import calibrate
    from color.outline import refine_outlines
    from color.decisions import decide
    from ocr.pipeline import run_ocr
    from output.exporter import finalize_text
    from positioning import position_subtitles, apply_positions
    from positioning.layout import wrap_generated
    from quality.checker import check, add_diagnostics
    from quality.review import generate_review

    cfg = upgrade(cfg)
    if Path(cfg.output_path).resolve() in (Path(cfg.ass_path).resolve(), Path(cfg.video_path).resolve()):
        raise ValueError("输出路径与输入相同")
    ass = parse_ass(cfg.ass_path)
    cache = Cache(cfg, ass.events)
    styles = parse_styles(ass)
    work = cache.root
    log("ASS %d 条事件，画布 %s", len(ass.events), ass.play_res)
    write(work/"style_palette.json", {n: asdict(s) for n, s in styles.items()})
    observations, tracks = run_ocr(cfg, ass, cache)
    refine_outlines(cache, observations)
    calibrate(cfg, observations)
    asr = run_asr(cfg, ass, cache)
    key = signature(cache.video, cache.timeline, asr, tracks, observations,
                    [(e.style, e.effect, e.text) for e in ass.events], styles, cfg.enable_multiline,
                    code=["align/text_timeline.py", "align/postprocess.py", "color/multiframe.py",
                          "color/outline.py"])
    data = cache.load("match", key, "matched", "track_colors", "track_classification")
    if data:
        matched = {int(i): m for i, m in data[0].items()}
    else:
        classify(tracks, observations, work)
        targets = [e for e in ass.events if not e.effect and not re.search(r"\\(?:p[1-9]|[kK])", e.text)]
        matched = match_events_to_tracks(targets, tracks, observations, asr, cfg, styles)
        cache.save("match", key, matched=matched,
                   track_colors={t["track_id"]: t["color"] for t in tracks},
                   track_classification={t["track_id"]: [t["content_type"], t["visual_type"]] for t in tracks})
    color_key = signature(key, matched, cfg.color_template_style, cfg.enable_color_correction,
                          cfg.color_min_confidence, [e.text for e in ass.events],
                          code=["color/decisions.py", "ass/styles.py"])
    colors = cache.load("color", color_key, "color_corrections", "generated_styles")
    if colors:
        decisions = {int(i): v for i, v in colors[0].items()}
        generated, palette = colors[1], dict(styles)
        for row in generated:
            palette[row["name"]] = styles[row["template"]].derive(
                row["name"], row["rgb"], row.get("outline"))
    else:
        decisions, generated, palette = decide(ass.events, matched, styles, cfg)
        cache.save("color", color_key, color_corrections=decisions, generated_styles=generated)
    originals, translations = _language(cfg, ass, cache, matched, asr)
    texts = {}
    for e in ass.events:
        if originals[e.id]["source"] == "protected" or (e.text and not cfg.enable_translate
                                                        and originals[e.id]["source"] == "ass"):
            texts[e.id] = e.text
        else:
            texts[e.id] = finalize_text(e.text, translations.get(e.id, ""))
            if cfg.enable_positioning and not e.text and decisions[e.id]["target"] in palette:
                style = palette[decisions[e.id]["target"]]
                texts[e.id] = wrap_generated(texts[e.id], style, ass.play_res[0], cfg.max_lines)
    positions = position_subtitles(cfg, ass, texts, matched, observations, palette, decisions)
    write(work/"positions.json", positions)
    final = apply_positions(texts, positions)
    write_ass(ass, cfg.output_path, final, {i: d["target"] for i, d in decisions.items()},
              generated, force_positioning=cfg.force_positioning)
    report = check(ass.events, final, originals, cfg)
    add_diagnostics(report, ass, matched, observations, decisions, positions, tracks)
    write(work/"quality_report.json", asdict(report))
    if cfg.enable_review:
        generate_review(report, ass.events, final, originals, str(work/"review.md"))
    log("生成 %s，匹配 %d 条，新增 %d 个样式，待审 %d 条", cfg.output_path, len(matched),
        len(generated), report.stats["review_events"])
    return cfg.output_path


def parse_args(argv):
    p = argparse.ArgumentParser(description="AI 字幕翻译流水线")
    for arg, field in [("ass", "ass_path"), ("video", "video_path"), ("out", "output_path"),
                       ("config", "config"), ("work-dir", "work_dir"), ("ocr-model-dir", "ocr_model_dir")]:
        p.add_argument("--"+arg, dest=field)
    p.add_argument("--ocr-backend", choices=["local", "llm"])
    p.add_argument("--ocr-device", choices=["auto", "cpu", "cuda", "directml"])
    p.add_argument("--ocr-preset", choices=["fast", "balanced", "high_quality"])
    for name in ("ocr", "asr", "translate", "positioning", "color-correction"):
        p.add_argument("--"+name, action=argparse.BooleanOptionalAction,
                       dest="enable_"+name.replace("-", "_"), default=None)
    p.add_argument("--refresh", dest="force_refresh", action="store_true", default=None)
    p.add_argument("--force-positioning", action="store_true", default=None)
    p.add_argument("--positioning-gap", type=float, help="间距占 PlayResY 的比例")
    return p.parse_args(argv)


def main(argv=None):
    args = vars(parse_args(argv))
    path = args.pop("config")
    setup_logging()
    try:
        cfg = upgrade(Config.load(path), path)
        for k, v in args.items():
            if v is not None:
                setattr(cfg, k, v)
        setup_logging(cfg.log_dir, cfg.log_file, cfg.log_level, cfg.log_console)
        start = time.perf_counter()
        build_pipeline(cfg)
        log("总耗时 %.1fs", time.perf_counter()-start)
        return 0
    except Exception:
        _PIPELINE_LOGGER.exception("流水线执行失败")
        return 1


if __name__ == "__main__":
    sys.exit(main())
