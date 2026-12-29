"""Paddle DB detector. Rectangles are in original normalized coordinates."""
import cv2
import numpy as np

from .runtime import Model


class Detector:
    def __init__(self, path, cfg):
        self.net = Model(path, cfg.ocr_device)
        self.limit = {"fast": 640, "balanced": 960, "high_quality": 1280}[cfg.ocr_preset]
        self.threshold = cfg.ocr_det_threshold

    def detect(self, frame):
        h, w = frame.shape[:2]
        scale = min(1, self.limit / max(w, h))
        width, height = (max(1, round(n * scale / 32)) * 32 for n in (w, h))
        image = cv2.resize(frame, (width, height)).astype(np.float32) / 255
        image -= (.485, .456, .406)
        image /= (.229, .224, .225)
        prob = self.net.run(np.ascontiguousarray(image.transpose(2, 0, 1)[None]))[0, 0]
        height, width = prob.shape
        contours = cv2.findContours((prob > .3).astype("uint8"), cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)[0]
        boxes = []
        for contour in contours:
            x, y, a, b = cv2.boundingRect(contour)
            if min(a, b) < 3:
                continue
            mask = np.zeros((b, a), np.uint8)
            cv2.fillPoly(mask, [contour], 1, offset=(-x, -y))
            score = cv2.mean(prob[y:y+b, x:x+a], mask)[0]
            if score < self.threshold:
                continue
            pad = .70 * a * b / (a + b)
            box = [max(0, (x-pad)/width), max(0, (y-pad)/height),
                   min(1, (x+a+pad)/width), min(1, (y+b+pad)/height)]
            boxes.append((box, round(score, 4), "", "unknown"))
        return boxes, (w/width, h/height)
