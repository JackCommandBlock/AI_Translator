from colorsys import rgb_to_hsv
from functools import lru_cache
import math

import cv2
import numpy as np


@lru_cache(maxsize=8192)
def lab(rgb):
    pixel = np.array([[rgb]], np.float32) / 255
    return cv2.cvtColor(pixel, cv2.COLOR_RGB2LAB)[0, 0].tolist()


def delta(a, b):
    return math.dist(lab(tuple(a)), lab(tuple(b)))


def hue_distance(a, b):
    h, s, v = rgb_to_hsv(*(x/255 for x in a))
    j, t, w = rgb_to_hsv(*(x/255 for x in b))
    if min(s, t) < .22 or min(v, w) < .25:
        return None
    return abs(((h-j)*360+180) % 360 - 180)


def fuse(samples):
    samples = [s for s in samples if s.get("rgb") and s.get("confidence", 0) > .25][:5]
    if not samples:
        return dict(rgb=None, confidence=None, frames=0, mode="unknown", dynamic=False)

    def agrees(a, b):
        hue = hue_distance(a["rgb"], b["rgb"])
        return (hue is None or hue < 16) and delta(a["rgb"], b["rgb"]) <= 12

    groups = [[b for b in samples if agrees(a, b)] for a in samples]
    group = max(groups, key=lambda g: sum(x["confidence"] for x in g))
    dynamic = any(a["confidence"] >= .7 and b["confidence"] >= .7 and
                  delta(a["rgb"], b["rgb"]) > 20 for a in group for b in samples)
    score = sum(s["confidence"] for s in group) / len(samples)
    colors = {k: np.median([s[k] for s in group if s.get(k)], axis=0).astype(int).tolist()
              for k in ("rgb", "fill", "outline") if any(s.get(k) for s in group)}
    return dict(**colors, confidence=round(score, 4), frames=len(group),
                mode=group[0].get("mode", "fill"), dynamic=dynamic)
