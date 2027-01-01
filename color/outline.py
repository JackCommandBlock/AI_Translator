"""Distinguish the stroke next to a glyph from a second, outer halo."""
import cv2
import numpy as np

from .extractor import K, _interior, peak
from .multiframe import delta, fuse
from stage_cache import signature


def _white_core(crop, fill):
    """A thick colored stroke inside a white halo can outnumber the white core."""
    if min(fill) > 180 or max(fill)-min(fill) < 60:
        return None
    _, s, v = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    core, ring = _interior((s >= 65) & (v >= 85))
    if core.sum() < .07*core.size or not ring.any():
        return None
    inner, purity = peak(crop[core])
    stroke, consistency = peak(crop[ring])
    if min(inner) > 205 and min(purity, consistency) > .92 and delta(stroke, fill) < 10:
        return inner
    return None


def measure_outline(crop, fill):
    """Sample the near side of the stroke, avoiding antialiasing and crop edges."""
    if crop is None or not fill or min(crop.shape[:2]) < 6:
        return {}
    # A white outer border can have the same color as the core. Exclude
    # background components connected to the crop edges before growing a ring.
    white = _white_core(crop, fill)
    fill = white or fill
    gap = np.subtract(crop, fill[::-1], dtype=np.float32)
    dist = np.sum(gap*gap, axis=2)
    mask = (dist < 55**2).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    x, y, w, h, area = stats.T
    valid = ((x > 0) & (y > 0) & (x+w < mask.shape[1]) & (y+h < mask.shape[0])
             & (area >= 6) & (area < .38*mask.size))
    valid[0] = False
    ink = valid[labels].astype(np.uint8)
    if ink.sum() < 16:
        return {}
    # The first pixel often mixes the core and the stroke.
    near = cv2.dilate(ink, K)
    far = cv2.dilate(near, K)
    ring = far > near
    pixels = crop[ring & (dist > 55**2)]
    if len(pixels) < 20:
        return {}
    dark = pixels.max(axis=1) < 85
    # A crisp one-pixel dark stroke can end before the second ring.
    thin = max(fill) > 145 and dark.mean() < .35
    if thin:
        first = near > ink
        adjacent = crop[first & (dist > 55**2)]
        if len(adjacent) >= 20 and (adjacent.max(axis=1) < 85).mean() > .75:
            ring, pixels = first, adjacent
            dark = pixels.max(axis=1) < 85
    if max(fill) > 145 and dark.mean() >= .35:
        body = pixels[dark]
        # Chroma subsampling blends the fill into the inner edge of a dark
        # stroke. Use its outer side too, stopping before the bright halo.
        if not thin:
            outer = crop[cv2.dilate(far, K) > far]
            solid = outer.max(axis=1) < 85
            if len(outer) and solid.mean() >= .25:
                body = np.concatenate([body, outer[solid]])
        rgb = np.median(body, axis=0)[::-1].astype(int).tolist()
    else:
        rgb, _ = peak(pixels)
    if max(rgb) <= 6:
        rgb = [0]*3
    elif min(rgb) >= 249:
        rgb = [255]*3
    if delta(fill, rgb) < 15:
        return {}
    similar = np.max(np.abs(pixels.astype(np.int16)-rgb[::-1]), axis=1) <= 38
    coverage = float(similar.sum()) / int(ring.sum())
    border = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])
    pollution = float((np.max(np.abs(border.astype(np.int16)-rgb[::-1]), axis=1) < 30).mean())
    confidence = min(1., coverage/.75) * min(1., int(similar.sum())/80) * (1-.6*pollution)
    result = dict(outline=rgb, outline_confidence=round(confidence, 4))
    if white and confidence >= .65:
        result.update(fill=white, mode="outline")
    return result


def refine_outlines(cache, observations):
    """Reuse existing representative crops, independently of the OCR model."""
    samples = [o for o in observations if o.get("crop") and o["color"].get("fill")]
    if not samples:
        return
    key = signature(cache.video, [(o["crop"], o["frame_index"], o["bbox"], o["color"]["fill"])
                                  for o in samples], code=["color/outline.py", "color/extractor.py"])
    cached = cache.load("outlines", key, "outline_samples")
    if cached:
        measurements = cached[0]
    else:
        measurements = {}
        for o in samples:
            path = cache.root/o["crop"]
            image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            measurements[o["crop"]] = measure_outline(image, o["color"]["fill"])
        cache.save("outlines", key, outline_samples=measurements)
    for o in samples:
        c = o["color"]
        measurement = measurements[o["crop"]]
        # An unverified outer halo must not become an override.
        c["outline_confidence"] = 0.
        c.update(measurement)


def fuse_colors(observations):
    """Vote on actual glyph fill and stroke independently, once per video frame."""
    frames = {}
    for o in observations:
        c = o["color"]
        if not c.get("rgb") or not c.get("confidence"):
            continue
        frame = o["frame_index"]
        if frame not in frames or frames[frame]["confidence"] < c["confidence"]:
            frames[frame] = c
    colors = list(frames.values())[:5]
    # rgb on a raw detection may be the speaker's accent (white core, colored edge).
    # ASS PrimaryColour must always describe the actual core.
    result = fuse([dict(c, rgb=c.get("fill") or c["rgb"]) for c in colors])
    strokes = []
    for c in colors:
        confidence = c.get("outline_confidence")
        # Count failed samples in the denominator, even if fuse discards them.
        if (c.get("outline") and (confidence or 0) > .25 and result["rgb"]
                and delta(c.get("fill") or c["rgb"], result["rgb"]) <= 12):
            strokes.append(dict(rgb=c["outline"], confidence=confidence))
    stroke = fuse(strokes)
    confidence = stroke["confidence"]
    if confidence is not None:
        confidence = round(confidence * len(strokes) / len(colors), 4)
    result.update(fill=result["rgb"], outline=stroke["rgb"], outline_confidence=confidence,
                  outline_frames=stroke["frames"], outline_dynamic=stroke["dynamic"])
    return result
