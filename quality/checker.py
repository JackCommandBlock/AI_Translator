"""生成 ASS 后的自动质量检查。"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class CheckIssue:
    event_id: int | None
    category: str
    message: str
    severity: str = "warning"  # error | warning


@dataclass
class QualityReport:
    issues: list[CheckIssue] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    events: list = field(default_factory=list)

    def add(self, event_id, category, message, severity="warning"):
        self.issues.append(CheckIssue(event_id, category, message, severity))


def _tag_balanced(text: str) -> bool:
    return text.count("{") == text.count("}")


def _line_len(text: str) -> list[int]:
    # 去掉标签，按换行切分后统计长度
    clean = re.sub(r"\{[^{}]*\}", "", text)
    return [len(line) for line in re.split(r"\\[Nn]|⏎", clean)]


def _has_japanese(text: str) -> bool:
    return any("\u3040" <= ch <= "\u30ff" for ch in text)


def check(events, translations: dict[int, str], originals: dict[int, dict], config=None) -> QualityReport:
    """执行全部自动检查。"""
    report = QualityReport()
    max_line = getattr(config, "max_chars_per_line", 42)
    max_lines = getattr(config, "max_lines", 2)
    ocr_th = getattr(config, "ocr_confidence_threshold", 0.6)
    asr_th = getattr(config, "asr_confidence_threshold", 0.5)
    translating = getattr(config, "enable_translate", True)
    n_translated = 0

    if len(translations) != len(events):
        report.add(None, "count_mismatch",
                   f"翻译结果数量 {len(translations)} 与事件数量 {len(events)} 不一致", "error")

    for ev in events:
        tid = ev.id
        original = originals.get(tid)
        translated = translations.get(tid, "")

        if ev.start_ms >= ev.end_ms:
            report.add(tid, "timeline_error", "开始时间大于等于结束时间", "error")

        if not re.sub(r"\{[^{}]*\}", "", translated).strip():
            report.add(tid, "empty_subtitle", "字幕正文为空", "warning")
        else:
            n_translated += 1

        if translating and translated and _has_japanese(translated):
            report.add(tid, "untranslated", "译文中仍残留原文（日语字符）", "warning")

        if not _tag_balanced(translated):
            report.add(tid, "broken_tags", "ASS 标签括号不匹配", "error")

        line_lens = _line_len(translated)
        if line_lens and max(line_lens) > max_line * 1.5:
            report.add(tid, "too_long", f"单行过长（{max(line_lens)} 字符）", "warning")
        if len(line_lens) > max_lines:
            report.add(tid, "too_many_lines", f"行数过多（{len(line_lens)} 行）", "warning")

        if original:
            conf = original.get("confidence")
            source = original.get("source", "")
            typ = original.get("type", "dialogue")
            if conf is not None and conf < (ocr_th if source != "asr" else asr_th):
                report.add(tid, "low_confidence",
                           f"{source}/{typ} 置信度低（{conf:.2f}）", "warning")
            if source == "ocr" and (conf is None or re.search("[A-Za-z]{4,}|�|^0{2,}$", original["text"])):
                report.add(tid, "ocr_uncertain", "识别置信度缺失或字符异常")
            if original.get("conflict"):
                report.add(tid, "ocr_asr_conflict", "OCR 与 ASR 结果存在冲突", "warning")
        else:
            report.add(tid, "no_original", "未能识别出原文，无法翻译", "warning")

    type_counts: dict[str, int] = {}
    for ev in events:
        rec = originals.get(ev.id, {})
        t = rec.get("type", "dialogue")
        type_counts[t] = type_counts.get(t, 0) + 1

    report.stats = {
        "total_events": len(events),
        "translated": n_translated if translating else 0,
        "nonempty": n_translated,
        "issue_count": len(report.issues),
        "error_count": sum(1 for i in report.issues if i.severity == "error"),
        "type_counts": type_counts,
    }
    return report


def add_diagnostics(report, ass, matched, observations, decisions, positions, tracks):
    from positioning.collision import inside, intersects, concurrent

    counts = dict(matched=len(matched), observations=len(observations), tracks=len(tracks),
                  cross_window=0, overlaps=0, out_of_bounds=0, row_jumps=0,
                  positioned=0, fallbacks=0, style_changes=0,
                  outline_reused=0, outline_created=0)
    previous = None
    for e in ass.events:
        i = e.id
        m, p, d = matched.get(i, {}), positions[i], decisions[i]
        ids = m.get("observation_ids", [])
        invalid = sum(not e.start_ms <= observations[j]["time_ms"] < e.end_ms for j in ids)
        if invalid:
            report.add(i, "cross_window", "观测不在事件时间窗内", "error")
            counts["cross_window"] += invalid
        for tid in m.get("track_ids", []):
            t = tracks[tid]
            frame_ids = [observations[j]["frame_index"] for j in t["observation_ids"]]
            if len(set(frame_ids)) != len(frame_ids) or not set(ids).intersection(t["observation_ids"]):
                report.add(i, "invalid_track", f"轨道 {tid} 观测异常", "error")
        if m.get("ambiguity"):
            report.add(i, "ambiguous", m["ambiguity"])
        if d["review"]:
            report.add(i, "color", "；".join(filter(None, [d["reason"], d.get("outline_reason")])))
        counts["outline_reused"] += d.get("outline_action") == "reuse"
        counts["outline_created"] += d.get("outline_action") == "create"
        if p["review"]:
            counts["fallbacks"] += 1
            report.add(i, "placement", p["reason"])
        counts["style_changes"] += d["original"] != d["target"]
        if p["bbox"]:
            if not inside(p["bbox"], *ass.play_res):
                counts["out_of_bounds"] += 1
                report.add(i, "bounds", "估算字幕框越界")
            for other in ass.events[:i]:
                b = positions[other.id]["bbox"]
                if b and concurrent(e, other) and intersects(p["bbox"], b):
                    counts["overlaps"] += 1
                    report.add(i, "collision", f"估算与事件 {other.id} 重叠")
        if p["tag"]:
            counts["positioned"] += 1
            if previous and 0 <= e.start_ms-previous.end_ms < 500:
                a, x, y = p["anchor"]
                a0, x0, y0 = positions[previous.id]["anchor"]
                if a == a0 and abs(x-x0) < .05*ass.play_res[0] and abs(y-y0) > .028*ass.play_res[1]:
                    counts["row_jumps"] += 1
                    report.add(i, "row_jump", "相邻字幕锚点纵向变化超过画面高度 2.8%")
            previous = e
        report.events.append(dict(event_id=i, track_ids=m.get("track_ids", []),
                                  ambiguity=m.get("ambiguity", ""), style=d, placement=p))
    report.stats.update(counts, review_events=len({i.event_id for i in report.issues if i.event_id is not None}),
                        issue_count=len(report.issues), error_count=sum(i.severity == "error" for i in report.issues))
