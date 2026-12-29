"""Dynamic-width Paddle CTC inference, review and candidate voting."""
from collections import defaultdict
from pathlib import Path
import math
import re

import cv2
import numpy as np

from .runtime import Model


class Recognizer:
    def __init__(self, path, device):
        self.net = Model(path, device)
        shape = self.net.input.shape
        if len(shape) != 4 or shape[1:3] != [3, 48] or isinstance(shape[3], int):
            raise ValueError(f"{path} 需要动态宽度 NCHW [N,3,48,W]，实际为 {shape}")
        dictionary = Path(path).with_suffix(".txt")
        raw = (dictionary.read_text(encoding="utf-8-sig") if dictionary.exists() else
               self.net.session.get_modelmeta().custom_metadata_map.get("character", ""))
        if not raw:
            raise FileNotFoundError(f"模型无内置字典，请准备 {dictionary}")
        self.chars = [""] + raw.rstrip("\r\n").split("\n") + [" "]
        classes = self.net.session.get_outputs()[0].shape[-1]
        if isinstance(classes, int) and classes != len(self.chars):
            raise ValueError(f"{path} 输出 {classes} 类，字典含 blank 和空格共 {len(self.chars)} 类")

    def decode(self, row):
        if row.ndim != 2 or row.shape[-1] != len(self.chars):
            raise ValueError("CTC 输出形状与字典不匹配")
        ids = row.argmax(axis=1)
        keep = (ids != 0) & (ids != np.roll(ids, 1))
        keep[0] = ids[0] != 0
        if not keep.any():
            return "", 0.
        return ("".join(self.chars[i] for i in ids[keep]).strip(),
                float(row[keep].max(axis=1).mean()))

    def predict(self, crops):
        groups = defaultdict(list)
        for i, crop in enumerate(crops):
            if crop.shape[0] > crop.shape[1] * 1.6:
                crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
            w = min(1536, math.ceil(48 * crop.shape[1] / crop.shape[0]))
            groups[max(128, math.ceil(w/64)*64)].append((i, w, crop))
        results = [None] * len(crops)
        for width, group in groups.items():
            for j in range(0, len(group), 6):
                chunk = group[j:j+6]
                batch = np.zeros((len(chunk), 3, 48, width), np.float32)
                for k, (_, w, crop) in enumerate(chunk):
                    batch[k, :, :, :w] = cv2.resize(crop, (w, 48)).transpose(2, 0, 1) / 127.5 - 1
                for (i, _, _), row in zip(chunk, self.net.run(batch), strict=True):
                    results[i] = self.decode(row)
        return results


def suspect(text, confidence, threshold):
    return (not text or confidence is None or confidence < threshold or "�" in text
            or len(text) < 2 or bool(re.search("[A-Za-z]{3,}", text)))


def vote(candidates):
    by_text = defaultdict(list)
    for c in candidates:
        if c["text"]:
            by_text[c["text"]].append(c["confidence"])
    if not by_text:
        return "", None, 0.
    scores = []
    for text, values in by_text.items():
        conf = max((v for v in values if v is not None), default=None)
        score = (conf or 0.) + .06 * (len(values)-1)
        if any(text in other and len(other) >= len(text)+2 and
               max((v or 0 for v in votes)) >= .72 for other, votes in by_text.items()):
            score -= .32
        if "�" in text:
            score -= .3
        scores.append((score, text, conf))
    score, text, conf = max(scores)
    return text, conf, score
