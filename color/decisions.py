"""Conservative palette reuse and deterministic, template-only style creation."""
from dataclasses import asdict, dataclass, replace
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
        size = abs(original.fontsize - s.fontsize) if original else 0.
        rows.append((d, s.name != getattr(original, "name", ""), outline, size, s.name))
    rows.sort()
    if not rows:
        return None, None, False
    best = rows[0]
    ambiguous = len(rows) > 1 and best[:4] == rows[1][:4]
    return palette[best[-1]], best[0], ambiguous


def _cluster(pending):
    groups = []
    for item in sorted(pending, key=lambda d: (d.rgb, d.event_id)):
        for g in groups:
            if all(delta(item.rgb, other.rgb) <= 5 for other in g):
                g.append(item)
                break
        else:
            groups.append([item])
    return groups


def decide(events, matches, styles, cfg):
    palette, generated, pending, decisions = dict(styles), [], [], {}
    template = _template(styles, cfg.color_template_style)
    for e in events:
        match = matches.get(e.id, {})
        c = match.get("color", {})
        rgb, conf = c.get("rgb"), c.get("confidence")
        d = StyleDecision(e.id, e.style, e.style, rgb, conf, c.get("mode", "unknown"))
        decisions[e.id] = d
        original = palette.get(e.style)
        if not cfg.enable_color_correction:
            d.reason = "已关闭"
        elif not match:
            d.reason = "无匹配轨道"
        elif (("#正文" not in e.style and e.style != "未定义") or e.effect
              or match["content_type"] in ("lyrics", "sfx")
              or re.search(r"\\(?:[1-4]?[cC](?![a-zA-Z])|[kK]|t\(|r|p[1-9])", e.text)):
            d.reason, d.review = "保护特殊样式或行内效果", True
        elif match.get("ambiguity") or c.get("dynamic"):
            d.reason, d.review = "轨道歧义或动态变色", True
        elif not rgb or conf is None or conf < cfg.color_min_confidence:
            d.reason, d.review = "取色证据不足", True
        else:
            named = not e.style.startswith("未定义")
            old = delta(original.primary, rgb) if original else None
            candidate, diff, ambiguous = _nearest(palette, original, rgb, c.get("outline"))
            d.delta_e = round(diff, 3) if diff is not None else None
            strong = c.get("frames", 0) >= 2 and conf >= max(.78, cfg.color_min_confidence)
            if named and old is not None and old <= 4:
                d.delta_e = round(old, 3)
                d.reason = "原具名样式匹配"
            elif named and (not strong or old is None or old <= 15):
                d.reason, d.review = "保留人工样式，纠正证据不足", old is None or old > 10
            elif diff is not None and diff <= 15:
                hue = hue_distance(candidate.primary, rgb)
                stroke_ok = c.get("outline") and delta(candidate.outline, c["outline"]) < 15
                if ambiguous:
                    d.reason, d.review = "同色角色无法区分", True
                elif diff <= 4 or (diff <= 10 and (strong or (stroke_ok and c.get("frames", 0) >= 2))
                                   and (hue is None or hue <= 18)):
                    d.target, d.action = candidate.name, "reuse"
                else:
                    d.reason, d.review = "色差或多帧一致性待复核", True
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
                d.delta_e = round(diff, 3)
                if not ambiguous and diff <= 5 and delta(nearest.primary, d.rgb) <= 5:
                    d.target, d.action = nearest.name, "reuse"
                else:
                    d.reason, d.review = "聚类后与已有样式接近", True
            continue
        base = "自动_%02X%02X%02X" % tuple(rgb)
        name, n = base+"#正文#1", 1
        while name in palette:
            n += 1
            name = f"{base}_{n}#正文#1"
        try:
            line = template.clone(name, rgb)
        except (IndexError, ValueError):
            for d in group:
                d.reason, d.review = "模板字段或主色无效", True
            continue
        generated.append(dict(name=name, template=template.name, line=line, rgb=rgb))
        palette[name] = replace(template, name=name, primary=tuple(rgb))
        for d in group:
            d.target, d.action, d.reason = name, "create", f"模板 {template.name}"
    return {i: asdict(d) for i, d in decisions.items()}, generated, palette
