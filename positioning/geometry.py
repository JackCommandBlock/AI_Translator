"""Only event-local observations contribute to the physical anchor."""
from collections import defaultdict
from statistics import median


def union(boxes):
    return [fn(c) for fn, c in zip((min, min, max, max), zip(*boxes))]


def event_frames(e, match, observations):
    by_frame = defaultdict(list)
    for i in match.get("observation_ids", []):
        o = observations[i]
        if not e.start_ms <= o["time_ms"] < e.end_ms:
            continue
        if o["detection_confidence"] is not None and o["detection_confidence"] < .4:
            continue
        by_frame[o["time_ms"]].append(o["bbox"])
    return {t: union(boxes) for t, boxes in by_frame.items()}


def representative_box(e, frames):
    if not frames:
        return None, False
    moving = any(max(c)-min(c) > .055 for c in zip(*frames.values()))
    if moving:
        mid = (e.start_ms+e.end_ms)/2
        return frames[min(frames, key=lambda t: abs(t-mid))], True
    return [median(c) for c in zip(*frames.values())], False


def event_box(e, match, observations):
    return representative_box(e, event_frames(e, match, observations))


def pixels(box, w, h):
    return [x*s for x, s in zip(box, (w, h, w, h))]


def bounds(x, y, alignment, width, height):
    left = x - ((alignment-1) % 3)*width/2
    top = y - (2-(alignment-1)//3)*height/2
    return [left, top, left+width, top+height]
