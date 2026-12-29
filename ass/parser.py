"""Preserve the physical line order and field spelling of UTF-8 ASS files."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


TIME_RE = re.compile(r"^(\d+):(\d{2}):(\d{2})\.(\d{2})$")


def parse_time(text: str) -> int:
    """'H:MM:SS.cc' -> 毫秒。"""
    m = TIME_RE.match(text.strip())
    if not m:
        raise ValueError(f"无法解析时间: {text!r}")
    h, mm, ss, cs = (int(x) for x in m.groups())
    return h * 3600_000 + mm * 60_000 + ss * 1000 + cs * 10


def format_time(ms: int) -> str:
    """毫秒 -> 'H:MM:SS.cc'。"""
    ms = max(0, int(ms))
    h, rem = divmod(ms, 3600_000)
    mm, rem = divmod(rem, 60_000)
    ss, rem = divmod(rem, 1000)
    cs = rem // 10
    return f"{h}:{mm:02d}:{ss:02d}.{cs:02d}"


@dataclass
class DialogueEvent:
    """单条 Dialogue 事件。"""
    id: int
    start_ms: int
    end_ms: int
    layer: str
    style: str
    name: str
    margin_l: str
    margin_r: str
    margin_v: str
    effect: str
    text: str
    raw_prefix: str = ""  # "Dialogue: Layer,Start,End,...,Effect,"
    start_raw: str = ""
    end_raw: str = ""

    line_index: int = -1
    prefix: str = ""
    columns: tuple = ()
    values: tuple = ()

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)


@dataclass
class AssFile:
    """ASS 文件的内存表示。"""
    header_lines: list[str] = field(default_factory=list)
    events_format_line: str = ""
    events: list[DialogueEvent] = field(default_factory=list)
    source_path: Path | None = None
    lines: list[str] = field(default_factory=list)
    bom: bool = False
    play_res: tuple = (384, 288)


DEFAULT_COLUMNS = "layer,start,end,style,name,marginl,marginr,marginv,effect,text".split(",")


def parse_ass(path: str | Path) -> AssFile:
    path = Path(path)
    raw = path.read_bytes()
    ass = AssFile(source_path=path, bom=raw.startswith(b"\xef\xbb\xbf"))
    ass.lines = raw.decode("utf-8-sig").splitlines(keepends=True)
    section, columns, res = "", DEFAULT_COLUMNS, {}
    for index, physical in enumerate(ass.lines):
        line = physical.rstrip("\r\n")
        key = line.strip().lower()
        if key.startswith("[") and key.endswith("]"):
            section = key
        if section == "[script info]" and key.startswith(("playresx:", "playresy:")):
            name, value = key.split(":", 1)
            res[name] = int(value)
        if section == "[events]":
            if key.startswith("format:"):
                ass.events_format_line = line
                columns = [c.strip() for c in key.split(":", 1)[1].split(",")]
            elif key.startswith("dialogue:"):
                ass.events.append(_parse_dialogue(line, len(ass.events), columns, index))
                continue
        ass.header_lines.append(line)
    x, y = res.get("playresx"), res.get("playresy")
    ass.play_res = (x or round((y or 288)*4/3), y or round((x or 384)*3/4))
    return ass


def _parse_dialogue(line, idx, columns=DEFAULT_COLUMNS, index=-1):
    prefix = re.match(r"(?i)\s*dialogue:\s*", line).group()
    i = columns.index("text")
    vals = line[len(prefix):].split(",", i)
    vals = vals[:-1] + vals[-1].rsplit(",", len(columns)-i-1)
    if len(vals) != len(columns):
        raise ValueError(f"Dialogue 字段不足，第 {index+1} 行")
    fields = dict(zip(columns, (v.strip() for v in vals)))
    start, end = fields["start"], fields["end"]
    return DialogueEvent(
        idx, parse_time(start), parse_time(end), fields.get("layer", "0"), fields["style"],
        fields.get("name", fields.get("actor", "")), fields.get("marginl", "0"),
        fields.get("marginr", "0"), fields.get("marginv", "0"), fields.get("effect", ""),
        vals[i], prefix + ",".join(vals[:i]) + ("," if i else ""), start, end,
        index, prefix, tuple(columns), tuple(vals),
    )
