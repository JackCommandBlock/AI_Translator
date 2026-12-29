"""Single-pass ASS-directed scan and independently cached track recognition."""
from dataclasses import asdict
import logging
import math
from pathlib import Path

import cv2
import numpy as np

from align.visual_tracker import VisualObservation, Tracker, dedup
from color.extractor import extract
from stage_cache import fingerprint, signature

log = logging.getLogger("pipeline.ocr")


def sampling(events, fps, count):
    frames, boundaries = set(), set()
    for e in events:
        d = e.duration_ms
        if not d:
            continue
        n = (2 if d < 300 else 3 if d < 800 else 5 if d < 2000 else
             7 if d <= 5000 else math.ceil(d / 500))
        first = math.ceil(e.start_ms*fps/1000)
        last = min(count-1, math.ceil(e.end_ms*fps/1000)-1)
        if first > last:
            if first < count:
                frames.add(first)
            continue
        picks = {min(last, max(first, round((e.start_ms + (i+.5)*d/n)*fps/1000)))
                 for i in range(n)}
        frames.update(picks)
        boundaries.add(min(picks))
    return frames, boundaries


def _observe(frame, frame_id, time_ms, detection, scale):
    box, score, text, kind = detection
    h, w = frame.shape[:2]
    x, y, r, b = (round(t*u) for t, u in zip(box, (w, h, w, h)))
    if min(r-x, b-y) < 4:
        return None
    crop = frame[y:b, x:r]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    color = extract(crop)
    border = np.r_[gray[0], gray[-1], gray[:, 0], gray[:, -1]]
    if b-y > (r-x)*1.5:
        visual = "vertical"
    elif (y+b)/2 > h*.67 and b-y > h*.038:
        visual = "subtitle"
    elif border.std() < 22 and (r-x) > w*.25:
        visual = "banner" if y < h*.2 else "card"
    elif b-y > .23*h:
        visual = "effect"
    elif color and b-y > .048*h:
        visual = "subtitle"
    elif r-x < .15*w:
        visual = "label"
    else:
        visual = "plain" if border.std() < 35 else "scene"
    obs = VisualObservation(-1, frame_id, time_ms, box, (w, h), scale, score,
                            float(cv2.Laplacian(gray, cv2.CV_32F).var()), float(gray.std()),
                            color, visual, text=text, content_type=kind)
    return obs, crop, gray


def _scan(cfg, events, folder):
    remote = cfg.ocr_backend == "llm"
    if remote:
        from .scene_text import SceneTextOCR
        from translate.client import build_client
        detector = SceneTextOCR(build_client(cfg), cfg.model, cfg.source_lang, cfg.llm_temperature)
    else:
        from .detector import Detector
        detector = Detector(Path(cfg.ocr_model_dir)/"det.onnx", cfg)
    cap = cv2.VideoCapture(str(cfg.video_path))
    tracker = Tracker(cfg, folder)
    try:
        fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or fps <= 0 or count <= 0:
            raise ValueError(f"无法读取视频 {cfg.video_path}")
        plan, boundaries = sampling(events, fps, count)
        prev, boxes, extra = None, [], set()
        last, scanned = max(plan, default=-1), 0
        for index in range(last+1):
            if not cap.grab():
                raise IOError(f"视频在第 {index} 帧解码失败")
            if index not in plan and index not in extra:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise IOError(f"无法读取第 {index} 帧")
            time_ms = round(index * 1000 / fps)
            thumb = cv2.resize(frame, (320, 192), interpolation=cv2.INTER_AREA)
            changed = prev is None or cv2.absdiff(thumb, prev).reshape(12, 16, 20, 16, 3).mean(
                axis=(1, 3, 4)).max() > 4
            boundary = index in boundaries
            if changed or boundary or index in extra:
                if remote:
                    boxes = [(b.box, b.confidence, b.text, b.type) for b in detector.recognize(frame)
                             if b.box and 0 <= b.box[0] < b.box[2] <= 1 and 0 <= b.box[1] < b.box[3] <= 1]
                    scale = (1, 1)
                else:
                    boxes, scale = detector.detect(frame)
                boxes, prev = dedup(boxes), thumb
            items = [_observe(frame, index, time_ms, item, scale) for item in boxes]
            conflict = tracker.update(time_ms, [i for i in items if i], boundary)
            if conflict and not boundary and index in plan and not remote:
                extra.add(index+max(1, round(.08*fps)))
            scanned += 1
            if scanned % 100 == 0:
                log.info("已采样 %d 帧，时间 %.1fs", scanned, time_ms/1000)
        observations, tracks = tracker.finish()
        return list(map(asdict, observations)), list(map(asdict, tracks))
    finally:
        cap.release()


def _recognize(cfg, root, observations, tracks):
    from .recognizer import Recognizer, suspect, vote
    candidates = [[] for _ in tracks]
    if cfg.ocr_backend == "llm":
        for t, votes in zip(tracks, candidates):
            for i in t["observation_ids"]:
                obs = observations[i]
                votes.append(dict(text=obs["text"], confidence=obs["detection_confidence"],
                                  observation_id=i, model="llm"))
    else:
        path = Path(cfg.ocr_model_dir)
        primary = Recognizer(path/"rec.onnx", cfg.ocr_device)

        def predict(model, jobs, name):
            for start in range(0, len(jobs), 32):
                chunk = jobs[start:start+32]
                crops = [cv2.imdecode(np.fromfile(root/observations[i]["crop"], np.uint8), 1)
                         for _, i in chunk]
                for (tid, i), (text, conf) in zip(chunk, model.predict(crops), strict=True):
                    candidates[tid].append(dict(text=text, confidence=conf, model=name, observation_id=i))

        def jobs(review, start, end):
            return [(t["track_id"], i) for t in review for i in t["representatives"][start:end]]

        predict(primary, jobs(tracks, 0, 1), "rec")
        review = [t for t, c in zip(tracks, candidates)
                  if suspect(*vote(c)[:2], cfg.ocr_review_threshold)
                  or cfg.ocr_preset == "high_quality"]
        predict(primary, jobs(review, 1, 2 if cfg.ocr_preset == "fast" else 5), "rec")
        if cfg.ocr_backup and review:
            if (path/"backup.onnx").exists():
                backup = Recognizer(path/"backup.onnx", cfg.ocr_device)
                predict(backup, jobs(review, 0, 2), "backup")
            else:
                log.warning("缺少可选备用识别权重 %s，使用主模型投票", path/"backup.onnx")
    result = []
    for t, c in zip(tracks, candidates):
        text, conf, rank = vote(c)
        result.append(dict(t, text=text, confidence=conf, rank=rank, candidates=c))
    return candidates, result


def run_ocr(cfg, ass, cache):
    if not cfg.enable_ocr:
        return [], []
    path = Path(cfg.ocr_model_dir)
    remote = cfg.ocr_backend == "llm"
    detector = (cfg.model, cfg.api_base_url, cfg.source_lang, cfg.llm_temperature) if remote else fingerprint(path/"det.onnx")
    key = signature(cache.video, cache.timeline, detector, cfg.ocr_backend, cfg.ocr_device,
                    cfg.ocr_preset, cfg.ocr_det_threshold, cfg.track_iou, cfg.track_hue, cfg.track_shift,
                    code=["ocr/pipeline.py", "ocr/runtime.py", "ocr/detector.py", "ocr/scene_text.py",
                          "align/visual_tracker.py", "color/extractor.py", "color/multiframe.py"])
    data = cache.load("visual", key, "detections", "visual_tracks")
    if not data or any(o["crop"] and not (cache.root/o["crop"]).exists() for o in data[0]):
        obs, tracks = _scan(cfg, ass.events, cache.root/"selected_crops")
        cache.save("visual", key, detections=obs, visual_tracks=tracks)
        data = None
    else:
        obs, tracks = data
    models = [fingerprint(path/(name+ext)) for name in ("rec", "backup") for ext in (".onnx", ".txt")]
    rec_key = signature(key, models, cfg.ocr_review_threshold, cfg.ocr_backup, code=["ocr/recognizer.py"])
    cached = cache.load("recognition", rec_key, "recognized_tracks", "ocr_candidates") if data else None
    if cached:
        return obs, cached[0]
    candidates, recognized = _recognize(cfg, cache.root, obs, tracks)
    cache.save("recognition", rec_key, recognized_tracks=recognized, ocr_candidates=candidates)
    return obs, recognized
