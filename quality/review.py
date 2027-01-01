"""生成人工审核清单（Markdown）。"""
from __future__ import annotations

from .checker import QualityReport


def generate_review(report: QualityReport, events, translations: dict[int, str],
                    originals: dict[int, dict], output_path: str) -> str:
    """把需要人工处理的项目整理为可读的审核文档。"""
    lines = [
        "# 人工审核清单",
        "",
        f"- 事件总数：{report.stats.get('total_events', 0)}",
        f"- 有正文：{report.stats.get('nonempty', 0)}",
        f"- 已翻译：{report.stats.get('translated', 0)}",
        f"- 问题数：{report.stats.get('issue_count', 0)}（其中错误 {report.stats.get('error_count', 0)}）",
        "",
        "## 待审核项目",
        "",
    ]
    ev_by_id = {ev.id: ev for ev in events}
    for issue in report.issues:
        ev = ev_by_id.get(issue.event_id) if issue.event_id is not None else None
        time_range = (
            f"{_ms_to_ts(ev.start_ms)} ~ {_ms_to_ts(ev.end_ms)}"
            if ev else "-"
        )
        original = originals.get(issue.event_id, {}) if issue.event_id is not None else {}
        lines.append(f"### [{issue.category}] #{issue.event_id}")
        lines.append(f"- 时间：{time_range}")
        lines.append(f"- 问题：{issue.message}")
        if original:
            lines.append(f"- 原文（{original.get('source','?')}）：{original.get('text','')}")
            lines.append(f"- 类型：{original.get('type','?')}")
            if original.get("ass_style"):
                lines.append(f"- 样式：{original.get('ass_style')}")
        if issue.event_id is not None:
            lines.append(f"- 输出：{translations.get(issue.event_id, '')}")
        lines.append("")
        lines.append("操作：确认 / 修改 / 跳过 / 重新翻译")
        lines.append("")

    lines.extend(["## 逐事件诊断", "",
                  "|事件|轨道|原样式 → 目标|字芯 RGB|主色 ΔE76|主色置信度|描边 RGB|描边 ΔE76|描边置信度|描边处理|锚点|说明|",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"])
    for row in report.events:
        d, p = row["style"], row["placement"]
        cells = [row["event_id"], row["track_ids"], d["original"]+" → "+d["target"],
                 d["rgb"], d["delta_e"], d["confidence"], d["outline"], d["outline_delta_e"],
                 d["outline_confidence"], {"keep": "保留", "reuse": "复用样式", "create": "新建样式"}[
                     d["outline_action"]], p["anchor"],
                 " / ".join(filter(None, [row["ambiguity"], d["reason"], d["outline_reason"], p["reason"]]))]
        lines.append("|"+"|".join(str(v).replace("|", "／") for v in cells)+"|")
    text = "\n".join(lines)
    from pathlib import Path
    Path(output_path).write_text(text, encoding="utf-8")
    return text


def _ms_to_ts(ms: int) -> str:
    h, rem = divmod(ms, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, rem = divmod(rem, 1000)
    return f"{h}:{m:02d}:{s:02d}.{rem//10:02d}"
