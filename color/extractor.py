"""Sample enclosed glyph cores separately from the surrounding stroke."""
import cv2
import numpy as np

K = np.ones((3, 3), np.uint8)


def _interior(mask):
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, K)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(1 - closed, connectivity=4)
    x, y, w, h, area = stats.T
    valid = ((x > 0) & (y > 0) & (x+w < mask.shape[1]) & (y+h < mask.shape[0])
             & (area > 5) & (area < .38 * mask.size))
    valid[0] = False
    inner = valid[labels].astype(np.uint8)
    core = cv2.erode(inner, K)
    ring = (cv2.dilate(inner, K, iterations=3) > 0) & mask
    return (core if core.sum() >= 16 else inner).astype(bool), ring


def peak(pixels):
    """BGR samples. Cap contributions and avoid averaging unrelated peaks."""
    p = pixels[::max(1, len(pixels)//4096)]
    hsv = cv2.cvtColor(p[None], cv2.COLOR_BGR2HSV)[0].astype(int)
    h, s, v = hsv.T
    chroma = (s >= 45) & (v > 60)
    if chroma.mean() > .5:
        hist = np.bincount(h[chroma], minlength=180)
        center = sum(np.roll(hist, k) for k in range(-4, 5)).argmax()
        use = chroma & (abs((h-center+90) % 180 - 90) < 11)
    else:
        center = np.bincount(v[~chroma]//24).argmax()*24 + 12
        use = ~chroma & (abs(v-center) <= 36)
    rgb = np.median(p[use], axis=0)[::-1].astype(int)
    return rgb.tolist(), float(use.mean())


def extract(crop):
    if min(crop.shape[:2]) < 6:
        return {}
    _, s, v = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    dark, white, colorful = v < 85, (s < 50) & (v > 200), (s >= 65) & (v >= 85)
    best, result = 0, {}
    for stroke in (dark, white, colorful):
        core, ring = _interior(stroke)
        count = int(core.sum())
        if count < 12 or ring.sum() < 10:
            continue
        fill, purity = peak(crop[core])
        outline, closure = peak(crop[ring])
        if np.linalg.norm(np.subtract(fill, outline)) < 45:
            continue
        border = np.concatenate((stroke[0], stroke[-1], stroke[:, 0], stroke[:, -1]))
        score = count * purity * closure * (1 - .65 * border.mean())
        if score <= best:
            continue
        best = score
        mode = ("outline" if min(fill) > 198 and max(outline)-min(outline) > 60
                and max(outline) > 110 and border.mean() < .5 else "fill")
        confidence = min(1., count/80) * (.6*purity + .4*closure) * (1-.35*border.mean())
        result = dict(fill=fill, outline=outline, rgb=outline if mode == "outline" else fill,
                      mode=mode, pixels=count, confidence=round(float(confidence), 4))
    return result
