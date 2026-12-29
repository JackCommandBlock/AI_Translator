"""Local font metrics with conservative fallback when a font is unavailable."""
from functools import lru_cache
from pathlib import Path
import os
import re
import unicodedata

from PIL import ImageFont
from ass.tags import TAG_RE
from .geometry import bounds, union


@lru_cache(maxsize=128)
def _font(name, bold, size):
    stem = name.replace(" ", "")
    directory = Path(os.environ.get("WINDIR", "C:/Windows"))/"Fonts"
    for file in (name, directory/(stem+("-Bold.ttf" if bold else "-Regular.ttf")),
                 directory/(stem+".ttf")):
        try:
            return ImageFont.truetype(str(file), size)
        except (OSError, ValueError):
            pass
    return None


def measure(text, style):
    lines = re.split(r"\\[nN]|⏎", TAG_RE.sub("", text).replace(r"\h", " "))
    size = max([style.fontsize] + [float(n) for n in re.findall(r"\\fs(\d+(?:\.\d+)?)", text)])
    font = _font(style.fontname, style.bold, max(1, round(size)))

    def line_width(line):
        if font:
            width = font.getlength(line)
        else:
            width = size*sum(1 if unicodedata.east_asian_width(c) in "FWA" else .62 for c in line)
        return width+max(0, len(line)-1)*style.spacing

    pad = 2*(style.outline_w+abs(style.shadow))
    width = max(map(line_width, lines))*style.scale_x/100 + pad
    return width, size*len(lines)*1.12*style.scale_y/100 + pad


def manual_bounds(e, style, size, w, h):
    align = re.search(r"\\an([1-9])", e.text)
    a = int(align[1]) if align else style.alignment
    pos = re.search(r"\\(pos|move)\(([^)]+)\)", e.text)
    if pos:
        nums = list(map(float, pos[2].split(",")[:4]))
        return union([bounds(x, y, a, *size) for x, y in zip(nums[::2], nums[1::2])])
    x = [int(e.margin_l or 0) or style.margin_l, w/2, w-(int(e.margin_r or 0) or style.margin_r)]
    mv = int(e.margin_v or 0) or style.margin_v
    return bounds(x[(a-1)%3], [h-mv, h/2, mv][(a-1)//3], a, *size)


def preferred_x(box, kind, w, tolerance):
    x = (box[0]+box[2])/2
    if kind in ("sign", "sfx"):
        tolerance = min(tolerance, .05)
    return w/2 if abs(x-w/2) <= w*tolerance else x


def proposals(box, kind, size, w, h, gap, obstacles, row, center):
    original_x = (box[0]+box[2])/2
    sides = (8, 2) if kind == "title" or box[1] < .23*h else (2, 8)
    for a in sides:
        offset = -gap if a == 2 else gap
        edge = 1 if a == 2 else 3
        original = box[edge]
        shared_x, shared_y = row.get(edge, (center, original))
        anchors = [shared_y, original]
        anchors += sorted({o[edge] for o in obstacles if (o[edge]-original)*offset > 0},
                          key=lambda y: abs(original-y))
        for anchor in dict.fromkeys(anchors):
            y = round(anchor+offset)
            for candidate in dict.fromkeys((shared_x, center, original_x)):
                x = round(max(size[0]/2, min(candidate, w-size[0]/2)))
                yield a, x, y, bounds(x, y, a, *size)


def wrap_generated(text, style, width, max_lines):
    """Balance long generated lines at whitespace or CJK boundaries, without shrinking."""
    if not text or "{" in text or r"\N" in text or max_lines < 2:
        return text
    if measure(text, style)[0] <= width:
        return text
    splits = sorted(range(1, len(text)), key=lambda i: (
        text[i-1].isascii() and text[i-1].isalnum() and text[i].isascii() and text[i].isalnum(),
        abs(i-len(text)/2)))
    for i in splits:
        candidate = text[:i].rstrip() + r"\N" + text[i:].lstrip()
        if measure(candidate, style)[0] <= width:
            return candidate
    return text
