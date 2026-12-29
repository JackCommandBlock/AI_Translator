"""Online one-to-one assignment using geometry and appearance only."""
from dataclasses import dataclass, field
from statistics import median

import cv2
import numpy as np

from color.multiframe import hue_distance


@dataclass
class VisualObservation:
    observation_id: int
    frame_index: int
    time_ms: int
    bbox: list
    original_size: tuple
    inverse_scale: tuple
    detection_confidence: float | None
    sharpness: float
    contrast: float
    color: dict
    visual_type: str
    crop: str | None = None
    text: str = ""
    content_type: str = "unknown"


@dataclass
class VisualTrack:
    track_id: int
    start_ms: int
    end_ms: int
    observation_ids: list = field(default_factory=list)
    representatives: list = field(default_factory=list)
    bbox: list = field(default_factory=list)
    visual_type: str = "unknown"


def area(b):
    return (b[2]-b[0])*(b[3]-b[1])


def overlap(a, b):
    cross = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return cross / max(.0000001, area(a)+area(b)-cross)


def dedup(detections):
    kept = []
    for item in sorted(detections, key=lambda d: -(d[1] or 0)):
        if not any(overlap(item[0], other[0]) > .76 for other in kept):
            kept.append(item)
    return sorted(kept, key=lambda d: (d[0][1], d[0][0]))


def _similarity(prev, obs, old, new, cfg):
    a, b = prev.bbox, obs.bbox
    iou = overlap(a, b)
    for k in (0, 1):
        u, v = a[k+2]-a[k], b[k+2]-b[k]
        distance = abs(a[k+2]+a[k]-b[k+2]-b[k])/2
        if min(u, v) < .65*max(u, v) or (iou < cfg.track_iou and distance > .55*max(u, v)):
            return 0
    if min(prev.color.get("confidence", 0), obs.color.get("confidence", 0)) > .65:
        hue = hue_distance(prev.color["rgb"], obs.color["rgb"])
        if hue is not None and hue > cfg.track_hue:
            return 0
    shift = cfg.track_shift
    scores = []
    for x, y in zip(old, new):
        if x.std() < 1 or y.std() < 1:
            continue
        padded = cv2.copyMakeBorder(x, shift, shift, shift, shift, cv2.BORDER_REPLICATE)
        scores.append(float(cv2.matchTemplate(padded, y, cv2.TM_CCOEFF_NORMED).max()))
    if not scores or max(scores) < .62 or sum(scores)/len(scores) < .45:
        return 0
    return .3*iou + .7*max(scores)


class Tracker:
    def __init__(self, cfg, folder):
        self.cfg, self.folder = cfg, folder
        self.observations, self.tracks = [], []
        self.active = {}
        self.crops = {}
        folder.mkdir(parents=True, exist_ok=True)

    def _finish(self, tid):
        track = self.tracks[tid]
        observations = [self.observations[i] for i in track.observation_ids]
        track.bbox = np.median([o.bbox for o in observations], axis=0).tolist()
        for i, crop in self.crops.pop(tid).items():
            path = self.folder / f"{tid}_{i}.png"
            cv2.imencode(".png", crop)[1].tofile(str(path))
            self.observations[i].crop = f"{self.folder.name}/{path.name}"
        del self.active[tid]

    def _retain(self, track, obs, crop):
        pool = self.crops.setdefault(track.track_id, {})
        pool[obs.observation_id] = crop
        ids = track.observation_ids
        middle = median(area(self.observations[i].bbox) for i in ids)
        selected = []

        def quality(i):
            o = self.observations[i]
            diversity = min((abs(o.time_ms-self.observations[j].time_ms) for j in selected), default=500)
            fade = .5 if len(ids) > 4 and i in (ids[0], ids[-1]) else 1.
            return (o.sharpness * min(1, area(o.bbox)/middle) * (20+o.contrast) * fade
                    * (.5 + min(diversity, 500)/1000))

        while len(selected) < min(len(pool), 5):
            selected.append(max((i for i in pool if i not in selected), key=quality))
        track.representatives = selected
        self.crops[track.track_id] = {i: pool[i] for i in selected}

    def update(self, time_ms, items, boundary=False):
        for tid in list(self.active):
            if boundary or time_ms-self.tracks[tid].end_ms > 950:
                self._finish(tid)
        edges, features = [], []
        for j, (obs, crop, gray) in enumerate(items):
            thumb = cv2.resize(gray, (128, 32), interpolation=cv2.INTER_AREA)
            feature = (thumb, cv2.Canny(thumb, 60, 140))
            features.append(feature)
            for tid, old in self.active.items():
                prev = self.observations[self.tracks[tid].observation_ids[-1]]
                if obs.frame_index == prev.frame_index:
                    continue
                score = _similarity(prev, obs, old, feature, self.cfg)
                if score:
                    edges.append((-score, tid, j))
        assigned, used = {}, set()
        for _, tid, j in sorted(edges):
            if tid not in used and j not in assigned:
                assigned[j] = tid
                used.add(tid)
        for j, (obs, crop, _) in enumerate(items):
            tid = assigned.get(j, len(self.tracks))
            if tid == len(self.tracks):
                self.tracks.append(VisualTrack(tid, time_ms, time_ms, visual_type=obs.visual_type))
            track = self.tracks[tid]
            obs.observation_id = len(self.observations)
            self.observations.append(obs)
            track.observation_ids.append(obs.observation_id)
            track.end_ms = time_ms
            self.active[tid] = features[j]
            self._retain(track, obs, crop)
        return len(items) != len(assigned)

    def finish(self):
        for tid in list(self.active):
            self._finish(tid)
        return self.observations, self.tracks
