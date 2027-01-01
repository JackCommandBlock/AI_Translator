"""Reuse matching styles and derive new color variants without editing the originals."""
from collections import defaultdict
from dataclasses import asdict, dataclass
import re
from statistics import median

from .multiframe import delta, hue_distance


@dataclass
class StyleDecision:
    event_id: int
    original: str
    target: str
    rgb: list | None
    confidence: float | None
    mode: str
    delta_e: float | None = None
    action: str = "keep"
    reason: str = ""
    review: bool = False
    outline: list | None = None
    outline_confidence: float | None = None
    outline_delta_e: float | None = None
    outline_action: str = "keep"
    outline_reason: str = ""


def _template(styles, configured):
    if configured in styles and configured.startswith("未定义"):
        return styles[configured]
    candidates = [s for s in styles.values() if s.name.split("#")[0] == "未定义"]
    return candidates[0] if len(candidates) == 1 else None


def _nearest(palette, original, rgb, stroke):
    rows = []
    for s in palette.values():
        if "#正文" not in s.name or s.name.startswith("未定义"):
            continue
        if "primarycolour" not in s.columns:
            continue
        d = delta(s.primary, rgb)
        outline = delta(stroke, s.outline) if stroke else 0.
        # Both colors must be close. A perfect stroke cannot excuse a wrong fill.
        pair = stroke and d <= 10 and outline <= 10 and _has_outline(s)
        size = abs(original.fontsize - s.fontsize) if original else 0.
        rows.append((not pair, d + .5*outline if pair else d, s.name != getattr(original, "name", ""),
                     outline, size, s.name))
    rows.sort()
    if not rows:
        return None, None, False
    best = rows[0]
    ambiguous = len(rows) > 1 and best[:-1] == rows[1][:-1]
    chosen = palette[best[-1]]
    return chosen, delta(chosen.primary, rgb), ambiguous


def _has_outline(style):
    if not style or style.outline_w <= 0:
        return False
    fields = dict(zip(style.columns, style.values))
    raw = fields.get("outlinecolour", "").strip()
    return (fields.get("borderstyle", "1").strip() == "1" and
            bool(re.fullmatch(r"(?i)&H(?!FF)[0-9a-f]{8}", raw)))


def _correct_outline(d, original, target, stroke, pending):
    """Collect reliable stroke corrections by the style chosen for the fill."""
    if not d.outline or not target:
        return
    distance = delta(target.outline, d.outline)
    d.outline_delta_e = round(distance, 3)
    if not _has_outline(target):
        d.outline_reason = "样式无可见描边"
    elif not stroke:
        d.outline_reason = "描边缺少稳定多帧证据"
        d.review |= distance > 10
    elif distance <= 10:
        if d.target != d.original and original and delta(original.outline, stroke) > 10:
            d.outline_action = "reuse"
    elif distance <= 15 or delta(target.primary, stroke) < 12:
        d.outline_reason, d.review = "描边色差或文字对比度待复核", True
    elif d.review and d.delta_e > 15:
        d.outline_reason = "主色尚未匹配，暂不创建描边样式"
    else:
        pending[d.target].append(d)


def _cluster(pending, field="rgb"):
    groups = []
    for item in sorted(pending, key=lambda d: (getattr(d, field), d.event_id)):
        for g in groups:
            if all(delta(getattr(item, field), getattr(other, field)) <= 5 for other in g):
                g.append(item)
                break
        else:
            groups.append([item])
    return groups


def _add_style(palette, generated, source, rgb, outline=None):
    base = "自动_%02X%02X%02X" % tuple(rgb)
    if outline is not None:
        base += "_描边_%02X%02X%02X" % tuple(outline)
    name, n = base+"#正文#1", 1
    while name in palette:
        n += 1
        name = f"{base}_{n}#正文#1"
    style = source.derive(name, rgb, outline)
    palette[name] = style
    generated[name] = dict(name=name, template=source.name, rgb=list(rgb), outline=outline,
                           line=style.prefix + ",".join(style.values))
    return name


def decide(events, matches, styles, cfg):
    palette, generated, pending, decisions = dict(styles), {}, [], {}
    eligible = {}
    recheck = []
    template = _template(styles, cfg.color_template_style)
    for e in events:
        match = matches.get(e.id, {})
        c = match.get("color", {})
        rgb, conf = c.get("fill") or c.get("rgb"), c.get("confidence")
        outline = c.get("outline")
        outline_conf = c.get("outline_confidence", conf) if outline else None
        d = StyleDecision(e.id, e.style, e.style, rgb, conf, c.get("mode", "unknown"),
                          outline=outline, outline_confidence=outline_conf)
        decisions[e.id] = d
        original = palette.get(e.style)
        if not cfg.enable_color_correction:
            d.reason = "已关闭"
        elif not match:
            d.reason = "无匹配轨道"
        elif (("#正文" not in e.style and e.style != "未定义") or e.effect
              or match["content_type"] in ("lyrics", "sfx")
              or re.search(r"\\(?:[1-4]?[cC](?![a-zA-Z])|[kK]|t\(|r|p[1-9]|[xy]?bord|3a|alpha)", e.text)):
            d.reason, d.review = "保护特殊样式或行内效果", True
        elif match.get("ambiguity") or c.get("dynamic") or c.get("outline_dynamic"):
            d.reason, d.review = "轨道歧义或动态变色", True
        elif not rgb or conf is None or conf < cfg.color_min_confidence:
            d.reason, d.review = "取色证据不足", True
        else:
            named = not e.style.startswith("未定义")
            old = delta(original.primary, rgb) if original else None
            reliable = ((outline_conf or 0) >= max(.75, cfg.color_min_confidence)
                        and c.get("outline_frames", c.get("frames", 0)) >= 2)
            stroke = outline if reliable else None
            eligible[e.id] = stroke
            candidate, diff, ambiguous = _nearest(palette, original, rgb, stroke)
            strong = c.get("frames", 0) >= 2 and conf >= max(.78, cfg.color_min_confidence)
            pair = (stroke and candidate and diff <= 10 and _has_outline(candidate)
                    and delta(candidate.outline, stroke) <= 10)
            if (named and old is not None and old <= 15 and strong and pair and _has_outline(original)
                    and diff <= max(old, 4)
                    and delta(original.outline, stroke) > 15 and not ambiguous):
                d.target, d.action, d.reason = candidate.name, "reuse", "复用主色和描边均匹配的样式"
            elif named and old is not None and old <= 4:
                d.reason = "原样式主色匹配"
            elif named and (not strong or old is None or old <= 15):
                d.reason, d.review = "保留人工样式，纠正证据不足", old is None or old > 10
            elif diff is not None and diff <= 15:
                hue = hue_distance(candidate.primary, rgb)
                stroke_ok = stroke and delta(candidate.outline, stroke) < 15
                if ambiguous:
                    d.reason, d.review = "同色角色无法区分", True
                    eligible.pop(e.id)
                elif diff <= 4 or (diff <= 10 and (strong or (stroke_ok and c.get("frames", 0) >= 2))
                                   and (hue is None or hue <= 18)):
                    d.target, d.action = candidate.name, "reuse"
                else:
                    d.reason, d.review = "色差或多帧一致性待复核", True
                    if strong and stroke and diff > 10:
                        recheck.append(d)
            elif not strong:
                d.reason, d.review = "新色缺少多帧证据", True
            elif not template:
                d.reason, d.review = "未定义模板缺失或不唯一", True
            else:
                pending.append(d)

    for group in _cluster(pending):
        rgb = [round(median(channel)) for channel in zip(*(d.rgb for d in group))]
        nearest, diff, ambiguous = _nearest(palette, template, rgb, None)
        if diff is not None and diff <= 15:
            for d in group:
                if not ambiguous and diff <= 5 and delta(nearest.primary, d.rgb) <= 5:
                    d.target, d.action = nearest.name, "reuse"
                else:
                    d.reason, d.review = "聚类后与已有样式接近", True
            continue
        try:
            name = _add_style(palette, generated, template, rgb)
        except (IndexError, ValueError):
            for d in group:
                d.reason, d.review = "模板字段或主色无效", True
            continue
        for d in group:
            d.target, d.action, d.reason = name, "create", f"模板 {template.name}"
    # A later event may have supplied a closer fill with the right outline.
    # Recheck the pair before generating outline variants.
    for d in recheck:
        stroke = eligible[d.event_id]
        candidate, diff, ambiguous = _nearest(palette, styles.get(d.original), d.rgb, stroke)
        if ambiguous or candidate.name in styles or diff > 10:
            continue
        hue = hue_distance(candidate.primary, d.rgb)
        if (_has_outline(candidate) and delta(candidate.outline, stroke) <= 10
                and (hue is None or hue <= 18)):
            d.target, d.action = candidate.name, "reuse"
            d.reason, d.review = "复用主色和描边均匹配的新样式", False
    outlines = defaultdict(list)
    for i, stroke in eligible.items():
        d = decisions[i]
        target = palette.get(d.target)
        d.delta_e = round(delta(target.primary, d.rgb), 3) if target else None
        _correct_outline(d, styles.get(d.original), target, stroke, outlines)

    for base in sorted(outlines):
        # Always reference an input style, even when both colors are new.
        source = styles[generated[base]["template"]] if base in generated else styles[base]
        for group in _cluster(outlines[base], "outline"):
            stroke = [round(median(channel)) for channel in zip(*(d.outline for d in group))]
            try:
                name = _add_style(palette, generated, source, palette[base].primary, stroke)
            except (IndexError, ValueError):
                for d in group:
                    d.outline_reason, d.review = "样式颜色字段无效，保留描边", True
                continue
            for d in group:
                d.target, d.action = name, "create"
                d.outline_action, d.outline_reason = "create", "新建描边样式"
                d.outline_delta_e = round(delta(stroke, d.outline), 3)

    # Drop intermediate fill-only styles when every occurrence needed a stroke.
    used = {d.target for d in decisions.values()}
    for name in generated.keys() - used:
        del palette[name]
        del generated[name]
    return {i: asdict(d) for i, d in decisions.items()}, list(generated.values()), palette
