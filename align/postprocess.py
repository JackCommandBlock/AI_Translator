"""Consolidate adjacent fragments and enumerate competing line groups."""
from collections import Counter
from difflib import SequenceMatcher
from itertools import combinations
import re

import cv2
import numpy as np

from color.multiframe import delta
from color.outline import fuse_colors
from .visual_tracker import overlap


def similarity(a, b):
    def norm(s):
        return "".join(c for c in s.lower() if c.isalnum())
    if not a or not b:
        return 0.
    return SequenceMatcher(None, norm(a), norm(b)).ratio()


def hint(event):
    meta = (event.style+" "+event.effect).lower()
    for kind, names in (
        ("lyrics", ("歌词", "lyrics", "karaoke")), ("narration", ("旁白", "narration")),
        ("title", ("标题", "title")), ("profile", ("介绍", "profile", "人名")),
        ("note", ("注释", "note", "注解")), ("sign", ("场景", "sign", "招牌")),
        ("sfx", ("音效", "sfx")), ("dialogue", ("正文", "dialogue", "default"))
    ):
        if any(x in meta for x in names):
            return kind
    return "unknown"


def _three_dots(crop):
    """A horizontal ellipsis has three compact, evenly spaced, filled components."""
    if crop is None or crop.shape[1] < 1.5*crop.shape[0]:
        return False
    h, w = crop.shape[:2]
    for mask in (crop.max(axis=2) > 110, crop.max(axis=2) < 100):
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
        dots = sorted((int(x+a/2), int(y+b/2), a) for x, y, a, b, n in stats[1:]
                      if 0 < x and x+a < w and 0 < y and y+b < h and .07*w < a < .24*w
                      and .8 < a/b < 1.25 and n > .6*a*b)
        if len(dots) != 3:
            continue
        x, y, size = zip(*dots)
        if (x[2]-x[0] > .4*w and abs(x[2]+x[0]-2*x[1]) < .05*w
                and max(y)-min(y) < .1*h and max(size) < 1.4*min(size)):
            return True
    return False


def classify(tracks, obs, root=None):
    common = Counter(round((t["bbox"][3]-t["bbox"][1])*50) for t in tracks
                     if t["visual_type"] == "subtitle")
    for t in tracks:
        samples = [obs[i] for i in t["representatives"]]
        t["color"] = fuse_colors(samples)
        kind = next((o["content_type"] for o in samples if o["content_type"] != "unknown"), None)
        x, y, r, b = t["bbox"]
        visual = t["visual_type"]
        if visual == "plain" and common[round((b-y)*50)] >= 3 and t["color"]["rgb"]:
            t["visual_type"] = visual = "subtitle"
        text = t["text"]
        if root and visual == "subtitle" and re.fullmatch("[08∞〇○]{1,4}", text):
            paths = [root/o["crop"] for o in samples if o.get("crop")][:3]
            votes = sum(_three_dots(cv2.imdecode(np.fromfile(p, np.uint8), 1)) for p in paths)
            if votes >= 2:
                t["text"] = text = "…"
                t["punctuation"] = True
        if not kind:
            if text.startswith(("♪", "♫")):
                kind = "lyrics"
            elif text.startswith(("※", "（", "(")):
                kind = "note"
            else:
                kind = {"subtitle": "dialogue", "card": "profile", "effect": "sfx",
                        "banner": "title", "scene": "sign", "vertical": "sign",
                        "label": "note"}.get(visual, "unknown")
        t["content_type"] = kind


def _compatible(a, b):
    ca, cb = a["color"], b["color"]
    if (min(ca.get("outline_confidence") or 0, cb.get("outline_confidence") or 0) >= .75
            and ca.get("outline") and cb.get("outline") and delta(ca["outline"], cb["outline"]) > 15):
        return False
    if min(ca["confidence"] or 0, cb["confidence"] or 0) < .6:
        return True
    return delta(ca["rgb"], cb["rgb"]) < 12


def consolidate(tracks, events, obs):
    """Split repeats at ASS starts, then join disjoint fragments inside a window."""
    boundaries = sorted({e.start_ms for e in events})
    result = []
    for t in tracks:
        if not t["text"]:
            continue
        cuts = [t["start_ms"]] + [b for b in boundaries if t["start_ms"] < b <= t["end_ms"]]
        for start, stop in zip(cuts, cuts[1:]+[t["end_ms"]+1]):
            ids = [i for i in t["observation_ids"] if start <= obs[i]["time_ms"] < stop]
            if ids:
                result.append(dict(t, start_ms=obs[ids[0]]["time_ms"], end_ms=obs[ids[-1]]["time_ms"],
                                   observation_ids=ids, members=[t["track_id"]],
                                   representatives=[i for i in t["representatives"] if i in ids]))
    merged = []
    for t in sorted(result, key=lambda t: t["start_ms"]):
        for prev in reversed(merged):
            gap = t["start_ms"]-prev["end_ms"]
            if not 0 < gap <= 500 or any(prev["end_ms"] < b <= t["start_ms"] for b in boundaries):
                continue
            if (overlap(prev["bbox"], t["bbox"]) > .27 and _compatible(prev, t)
                    and similarity(prev["text"], t["text"]) >= .78):
                prev["end_ms"] = t["end_ms"]
                prev["observation_ids"].extend(t["observation_ids"])
                prev["representatives"].extend(t["representatives"])
                prev["members"].extend(t["members"])
                if (prev["confidence"] or 0) < (t["confidence"] or 0):
                    prev.update(text=t["text"], confidence=t["confidence"])
                break
        else:
            merged.append(t)
    return merged


def combinations_for(lines, obs, speech):
    for a, b in combinations(lines, 2):
        if a["bbox"][1] > b["bbox"][1]:
            a, b = b, a
        x, y, r, bottom = a["bbox"]
        l, top, right, end = b["bbox"]
        h, k = bottom-y, end-top
        if (not -.25*h <= top-bottom <= .85*h or min(h, k) < .67*max(h, k)
                or min(right, r) <= max(x, l) or not _compatible(a, b)):
            continue
        frames = [{obs[i]["frame_index"] for i in t["observation_ids"]} for t in (a, b)]
        together = len(frames[0] & frames[1])/len(frames[0] | frames[1])
        if together < .55:
            continue
        text = a["text"] + r"\N" + b["text"]
        gain = similarity(speech, text.replace(r"\N", "")) - max(
            similarity(speech, line["text"]) for line in (a, b))
        if gain < -.22:
            continue
        yield dict(a, text=text, members=a["members"]+b["members"],
                   observation_ids=a["observation_ids"]+b["observation_ids"],
                   representatives=a["representatives"]+b["representatives"],
                   confidence=min(a["confidence"], b["confidence"]) if
                   None not in (a["confidence"], b["confidence"]) else None,
                   multiline=.09*together + .2*gain)
