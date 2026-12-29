"""Reserve manual layouts before placing automatic subtitles. No external services."""
from collections import defaultdict
from dataclasses import dataclass, asdict
import re

from ass.styles import AssStyle
from ass.tags import TAG_RE
from .collision import concurrent, inside, intersects
from .geometry import event_frames, representative_box, pixels, union
from .layout import manual_bounds, measure, preferred_x, proposals
from .stabilization import rows


@dataclass
class Placement:
    event_id: int
    tag: str = ""
    anchor: tuple | None = None
    bbox: list | None = None
    reason: str = ""
    review: bool = False
    moving: bool = False


def position_subtitles(cfg, ass, texts, matches, obs, palette, decisions):
    w, h = ass.play_res
    result, sources, sizes, defaults, automatic = {}, {}, {}, {}, []
    centers, alignments, extents, stable = {}, {}, {}, {}
    events = ass.events
    # Nearby card text can obstruct a shared anchor even without its own ASS event.
    # It is an obstacle only, never a source for the event's position.
    cards = defaultdict(set)
    for o in obs:
        if o.get("visual_type") in ("card", "banner") and (o.get("detection_confidence") or 0) >= .6:
            cards[o["time_ms"]].add(tuple(pixels(o["bbox"], w, h)))
    card_obstacles = {}
    for e in events:
        i = e.id
        match = matches.get(i, {})
        style = palette.get(decisions[i]["target"], AssStyle(e.style))
        frames = event_frames(e, match, obs)
        box, moving = representative_box(e, frames)
        if box:
            sources[i] = pixels(box, w, h)
            extents[i] = pixels(union(frames.values()), w, h)
        p = result[i] = Placement(i, moving=moving)
        text = texts[i]
        if not TAG_RE.sub("", text).strip():
            p.reason = "无正文"
            continue
        sizes[i] = measure(text, style)
        defaults[i] = p.bbox = manual_bounds(e, style, sizes[i], w, h)
        if not cfg.enable_positioning:
            p.reason = "定位已关闭"
        elif (e.effect or style.angle or match.get("content_type") == "lyrics"
              or re.search(r"\\(?:move|t\(|r|org|i?clip|p[1-9]|fr|k|K)", text)):
            p.reason = "人工特效或固定布局"
        elif not cfg.force_positioning and (re.search(r"\\(?:pos|an\d|a\d)", text)
                                            or any(int(n or 0) for n in (e.margin_l, e.margin_r, e.margin_v))):
            p.reason = "保留人工位置"
        elif not box:
            p.reason, p.review = "无事件内可靠框", bool(match)
        else:
            automatic.append(e)
            card_obstacles[i] = {rect for t in frames for rect in cards.get(t, ())}
            kind = match["content_type"]
            centers[i] = preferred_x(sources[i], kind, w, cfg.positioning_center_tolerance)
            if style.name in palette:
                alignments[i] = style.alignment
            # Progressive text can grow horizontally without changing its row.
            if kind in ("dialogue", "narration", "note"):
                if not moving or all(
                    preferred_x(pixels(b, w, h), kind, w, cfg.positioning_center_tolerance) == w/2
                    and b[1]*h - extents[i][1] <= h*cfg.positioning_row_tolerance
                    and extents[i][3] - b[3]*h <= h*cfg.positioning_row_tolerance
                    for b in frames.values()
                ):
                    stable[i] = extents[i]
    snapped = rows(stable, centers, w*cfg.positioning_x_tolerance, h*cfg.positioning_row_tolerance)
    fixed = {i for i, p in result.items() if p.reason and p.bbox}
    # A failed event must reserve its default rectangle too. Restart only when
    # that fallback collides with an earlier automatic placement.
    while True:
        occupied = {i: defaults[i] for i in fixed}
        restart = False
        for e in sorted(automatic, key=lambda event: (event.start_ms, event.id)):
            i = e.id
            if i in fixed:
                continue
            active = [a.id for a in events if concurrent(e, a)]
            obstacles = [extents[j] for j in active if j in extents]
            obstacles.extend(card_obstacles[i])
            obstacles += [occupied[j] for j in active if j in occupied]
            p = result[i]
            for a, x, y, rect in proposals(sources[i], matches[i]["content_type"], sizes[i],
                                           w, h, h*cfg.positioning_gap, obstacles,
                                           snapped.get(i, {}), centers[i]):
                if inside(rect, w, h) and not any(intersects(rect, b) for b in obstacles):
                    override = "" if a == alignments.get(i) else rf"\an{a}"
                    p.tag = rf"{{{override}\pos({x},{y})}}"
                    p.anchor, p.bbox = (a, x, y), rect
                    occupied[i] = rect
                    break
            else:
                result[i] = Placement(i, bbox=defaults[i], reason="无安全位置，保留默认布局", review=True)
                fixed.add(i)
                restart = any(j in occupied and j not in fixed and intersects(defaults[i], occupied[j])
                              for j in active)
                occupied[i] = defaults[i]
                if restart:
                    break
        if not restart:
            break
    return {i: asdict(p) for i, p in result.items()}


def apply_positions(texts, positions):
    output = dict(texts)
    for i, p in positions.items():
        if p["tag"]:
            text = re.sub(r"\\(?:pos\([^)]+\)|an\d|a\d+)", "", texts[i])
            output[i] = p["tag"] + text.replace("{}", "")
    return output
