"""ONNX Runtime provider negotiation shared by DB and CTC."""
import logging
from pathlib import Path

import onnxruntime as ort

log = logging.getLogger("pipeline.ocr")
PROVIDERS = {"cuda": "CUDAExecutionProvider", "directml": "DmlExecutionProvider",
             "cpu": "CPUExecutionProvider"}


class Model:
    def __init__(self, path, device):
        if not Path(path).is_file() or not Path(path).stat().st_size:
            raise FileNotFoundError(f"缺少 OCR 权重 {path}，请按 README 准备或运行 python -m ocr.prepare")
        self.path = path
        if device not in (*PROVIDERS, "auto"):
            raise ValueError(f"未知 OCR 设备 {device}")
        choices = list(PROVIDERS) if device == "auto" else [device, "cpu"]
        available = ort.get_available_providers()
        self.providers = [PROVIDERS[k] for k in dict.fromkeys(choices) if PROVIDERS[k] in available]
        if device != "auto" and PROVIDERS[device] not in available:
            log.warning("%s 不可用，将使用 CPU", device)
        self._open()

    def _open(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        while self.providers:
            provider = self.providers.pop(0)
            options.enable_mem_pattern = provider != PROVIDERS["directml"]
            try:
                session = ort.InferenceSession(str(self.path), options, providers=[provider])
                actual = session.get_providers()[0]
                if actual != provider and self.providers:
                    continue
                self.session, self.provider = session, actual
                self.input = session.get_inputs()[0]
                log.info("%s 运行后端 %s", self.path, actual)
                return
            except Exception as exc:
                if not self.providers:
                    raise
                log.warning("%s 加载失败 %s", provider, exc)
        raise RuntimeError("未找到可用的 ONNX Runtime 执行后端")

    def run(self, batch):
        while True:
            try:
                return self.session.run(None, {self.input.name: batch})[0]
            except Exception as exc:
                if not self.providers:
                    raise
                log.warning("%s 推理失败 %s", self.provider, exc)
                self._open()
