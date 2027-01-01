"""Preserve raw V4+ style fields alongside typed color and layout values."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace


_COLOR_RE = re.compile(
    r"(?i)&H([0-9A-Fa-f]{2})([0-9A-Fa-f]{2})([0-9A-Fa-f]{2})([0-9A-Fa-f]{2})"
)


def _f(value, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _i(value, default: int) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _b(value) -> bool:
    v = str(value or "").strip().lower()
    return v in ("1", "-1", "true", "yes", "on")


def parse_ass_color(value: str) -> tuple[int, int, int]:
    # &HAABBGGRR -> (R, G, B)，AA 为透明度，这里忽略
    m = _COLOR_RE.match((value or "").strip())
    if not m:
        return (255, 255, 255)
    a, b, g, r = (int(x, 16) for x in m.groups())
    return (r, g, b)


@dataclass
class AssStyle:
    name: str
    fontname: str = ""
    fontsize: float = 20.0
    primary: tuple[int, int, int] = (255, 255, 255)
    secondary: tuple[int, int, int] = (255, 0, 0)
    outline: tuple[int, int, int] = (0, 0, 0)
    back: tuple[int, int, int] = (0, 0, 0)
    bold: bool = False
    italic: bool = False
    alignment: int = 2      # 1-9，仅作弱信号
    outline_w: float = 2.0
    shadow: float = 0.0
    margin_l: int = 10
    margin_r: int = 10
    margin_v: int = 10
    alpha: int = 0
    scale_x: float = 100
    scale_y: float = 100
    spacing: float = 0
    angle: float = 0
    columns: tuple = ()
    values: tuple = ()
    prefix: str = ""
    line_index: int = -1

    def derive(self, name, rgb, outline=None):
        """Copy the raw style, preserving alpha and untouched field formatting."""
        vals = list(self.values)
        for field, color in (("primarycolour", rgb), ("outlinecolour", outline)):
            if color is None:
                continue
            i = self.columns.index(field)
            old = vals[i]
            if not _COLOR_RE.fullmatch(old.strip()):
                raise ValueError(f"模板 {field} 必须为 &HAABBGGRR")
            if parse_ass_color(old) != tuple(color):
                vals[i] = re.sub(r"(?i)(?<=&H..)[a-f0-9]{6}", "%02X%02X%02X" % tuple(color[::-1]), old)
        i = self.columns.index("name")
        vals[i] = vals[i].replace(self.name, name, 1)
        return replace(self, name=name, primary=tuple(rgb), values=tuple(vals),
                       outline=self.outline if outline is None else tuple(outline))

    def clone(self, name, rgb, outline=None):
        return self.prefix + ",".join(self.derive(name, rgb, outline).values)


def parse_styles(ass) -> dict[str, AssStyle]:
    styles: dict[str, AssStyle] = {}
    in_styles = False
    fmt: dict[str, int] = {}
    for index, line in enumerate(ass.lines):
        s = line.strip()
        low = s.lower()
        if low == "[v4+ styles]":
            in_styles = True
            fmt.clear()
            continue
        if not in_styles:
            continue
        if low.startswith("["):
            in_styles = False
            continue
        if low.startswith("format:"):
            cols = [c.strip() for c in s.split(":", 1)[1].split(",")]
            fmt = {c.lower(): i for i, c in enumerate(cols)}
            continue
        if low.startswith("style:"):
            raw = line.rstrip("\r\n")
            prefix = re.match(r"(?i)\s*style:\s*", raw).group()
            fields = raw[len(prefix):].split(",")
            vals = [v.strip() for v in fields]

            def get(name, default=""):
                i = fmt.get(name.lower())
                return vals[i] if i is not None and i < len(vals) else default

            name = get("Name")
            if not name:
                continue
            styles[name] = AssStyle(
                name=name, prefix=prefix, line_index=index, columns=tuple(fmt), values=tuple(fields),
                scale_x=_f(get("ScaleX"), 100), scale_y=_f(get("ScaleY"), 100),
                spacing=_f(get("Spacing"), 0), angle=_f(get("Angle"), 0),
                fontname=get("Fontname"),
                fontsize=_f(get("Fontsize"), 20.0),
                primary=parse_ass_color(get("PrimaryColour")),
                alpha=int(get("PrimaryColour")[2:4], 16) if _COLOR_RE.fullmatch(get("PrimaryColour")) else 0,
                secondary=parse_ass_color(get("SecondaryColour")),
                outline=parse_ass_color(get("OutlineColour")),
                back=parse_ass_color(get("BackColour")),
                bold=_b(get("Bold")),
                italic=_b(get("Italic")),
                alignment=_i(get("Alignment"), 2),
                outline_w=_f(get("Outline"), 2.0),
                shadow=_f(get("Shadow"), 0.0),
                margin_l=_i(get("MarginL"), 10),
                margin_r=_i(get("MarginR"), 10),
                margin_v=_i(get("MarginV"), 10),
            )
    return styles


def style_for_events(ass, events) -> dict[int, AssStyle]:
    styles = parse_styles(ass)
    return {ev.id: styles[ev.style] for ev in events if ev.style in styles}
