"""Patch only authorized fields, validate a temporary ASS, then publish atomically."""
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from .parser import parse_ass
from .styles import parse_styles
from .tags import TAG_RE


def _validate(ass, output, texts, styles, generated, force_positioning):
    if len(output.events) != len(ass.events):
        raise ValueError("输出事件数改变")
    for old, new in zip(ass.events, output.events):
        for col, a, b in zip(old.columns, old.values, new.values, strict=True):
            if col not in ("style", "text") and a != b:
                raise ValueError(f"事件 {old.id} 字段 {col} 改变")
        if new.style != styles.get(old.id, old.style) or new.text != texts.get(old.id, old.text):
            raise ValueError(f"事件 {old.id} 写回不一致")
        tags = iter(TAG_RE.findall(new.text))
        manual = old.text
        if force_positioning and new.text != old.text and re.match(r"\{(?:\\an[1-9])?\\pos\(", new.text):
            manual = re.sub(r"\\(?:pos\([^)]+\)|an\d|a\d+)", "", manual).replace("{}", "")
        if any(tag not in tags for tag in TAG_RE.findall(manual)):
            raise ValueError(f"事件 {old.id} 人工标签丢失")
    after = parse_styles(output)
    extra = set()
    for item in generated:
        new = after[item["name"]]
        if new.values != tuple(item["line"][len(new.prefix):].split(",")):
            raise ValueError("新增样式字段被修改")
        extra.add(new.line_index)
    indices = {e.line_index for e in output.events} | extra
    if [s.rstrip("\r\n") for i, s in enumerate(output.lines) if i not in indices] != ass.header_lines:
        raise ValueError("注释、章节或原样式发生变化")


def write_ass(ass, output_path, texts=None, styles=None, generated=(), force_positioning=False):
    path = Path(output_path)
    if ass.source_path and path.resolve() == ass.source_path.resolve():
        raise ValueError("禁止覆盖输入 ASS")
    texts, styles = texts or {}, styles or {}
    lines = ass.lines.copy()
    for ev in ass.events:
        fields = list(ev.values)
        if ev.id in styles and styles[ev.id] != ev.style:
            i = ev.columns.index("style")
            fields[i] = fields[i].replace(ev.style, styles[ev.id], 1)
        fields[ev.columns.index("text")] = texts.get(ev.id, ev.text)
        line = lines[ev.line_index]
        lines[ev.line_index] = ev.prefix + ",".join(fields) + line[len(line.rstrip("\r\n")):]
    palette = parse_styles(ass)
    names = set(palette)
    additions = {}
    for item in generated:
        template = palette[item["template"]]
        name = item["name"]
        if name in names or item["line"] != template.clone(name, item["rgb"], item.get("outline")):
            raise ValueError("样式重名或模板字段变化")
        names.add(name)
        idx = max(s.line_index for s in palette.values() if s.columns == template.columns)
        additions.setdefault(idx, []).append(item["line"])
    for idx, rows in additions.items():
        sep = "\r\n" if lines[idx].endswith("\r\n") else "\n"
        lines[idx] = lines[idx].rstrip("\r\n") + sep + sep.join(rows) + sep
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".ass", delete=False) as tmp:
        temp = Path(tmp.name)
        tmp.write("".join(lines).encode("utf-8-sig" if ass.bom else "utf8"))
    try:
        _validate(ass, parse_ass(temp), texts, styles, generated, force_positioning)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
