"""Whisper / faster-whisper 语音识别。"""
from __future__ import annotations

import logging
import math
import sys
import time
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path


logger = logging.getLogger("pipeline.asr")


@dataclass
class ASRWord:
    start_ms: int
    end_ms: int
    word: str


@dataclass
class ASRSegment:
    start_ms: int
    end_ms: int
    text: str
    confidence: float
    words: list[ASRWord] = field(default_factory=list)


def _seg_confidence(avg_logprob: float | None) -> float:
    if avg_logprob is None:
        return 0.5
    return min(1.0, max(0.0, math.exp(avg_logprob)))


def _preload_cublas():
    """让 CTranslate2 在 Windows 上按 DLL 名称加载到 pip 安装的 cuBLAS。"""
    if sys.platform != "win32":
        return
    import ctypes

    try:
        package = metadata.distribution("nvidia-cublas-cu12")
    except metadata.PackageNotFoundError:
        return  # 未安装 pip 包时仍可使用系统 CUDA。

    # CTranslate2 在首次推理时才加载 cuBLAS，仅用 add_dll_directory 不生效。
    path = package.locate_file("nvidia/cublas/bin/cublas64_12.dll")
    try:
        return ctypes.WinDLL(str(path))
    except OSError as exc:
        logger.warning("预加载 %s 失败，将尝试系统 CUDA：%s", path, exc)


def _faster_device() -> str:
    import ctranslate2

    try:
        return "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    except (RuntimeError, OSError) as exc:
        logger.warning("CTranslate2 检测 CUDA 失败，使用 CPU：%s", exc)
        return "cpu"


class ASREngine:
    """统一封装 faster-whisper / openai-whisper。"""

    def __init__(self, config=None):
        self.config = config
        self.model_size = getattr(config, "asr_model_size", "small")
        self.language = _whisper_lang(getattr(config, "source_lang", "ja"))
        self.device = getattr(config, "asr_device", "auto")
        self._backend = None
        self._model = None
        self._cublas = None

    def _load(self):
        if getattr(self.config, "asr_backend", "auto") == "whisper":
            return self._load_openai()
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            logger.info("faster-whisper 不可用，回退到 openai-whisper")
            return self._load_openai()

        self._backend = "faster_whisper"
        if self.device == "auto":
            self.device = _faster_device()
        if self.device == "cuda":
            self._cublas = _preload_cublas()
        compute_type = "float16" if self.device == "cuda" else "int8"
        logger.info(
            "使用 faster-whisper，模型 %s，设备 %s，精度 %s",
            self.model_size, self.device, compute_type,
        )
        self._model = WhisperModel(
            self.model_size, device=self.device, compute_type=compute_type,
            **({"local_files_only": True} if getattr(self.config, "enable_translate", True) is False else {}),
        )

    def _load_openai(self):
        import whisper

        if self.device == "auto":
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._backend = "whisper"
        logger.info("使用 openai-whisper，模型 %s，设备 %s", self.model_size, self.device)
        self._model = whisper.load_model(self.model_size, device=self.device)

    def transcribe(self, audio_path: str | Path) -> list[ASRSegment]:
        start = time.perf_counter()
        logger.info("开始语音识别：%s", audio_path)
        audio_path = str(audio_path)
        try:
            if self._model is None:
                self._load()
            if self._backend == "faster_whisper":
                result = self._transcribe_faster(audio_path)
            else:
                result = self._transcribe_openai(audio_path)
        except RuntimeError as exc:
            # 加载模型和迭代转写结果时都可能触发 CUDA 运行库错误。
            gpu_error = any(name in str(exc).lower() for name in ("cuda", "cublas", "cudnn"))
            if self._backend != "faster_whisper" or self.device != "cuda" or not gpu_error:
                raise
            logger.warning("GPU 识别失败，回退 CPU：%s", exc)
            self.device = "cpu"
            self._model = None
            self._load()
            result = self._transcribe_faster(audio_path)
        logger.info(
            "语音识别完成，设备 %s，片段 %d，耗时 %.1fs",
            self.device, len(result), time.perf_counter() - start,
        )
        return result

    def _transcribe_faster(self, audio_path: str) -> list[ASRSegment]:
        segments_iter, _info = self._model.transcribe(
            audio_path,
            language=self.language,
            word_timestamps=True,
            vad_filter=True,
            beam_size=5,
        )
        out: list[ASRSegment] = []
        for seg in segments_iter:
            words = [
                ASRWord(int(w.start * 1000), int(w.end * 1000), w.word)
                for w in (seg.words or [])
            ]
            out.append(
                ASRSegment(
                    start_ms=int(seg.start * 1000),
                    end_ms=int(seg.end * 1000),
                    text=seg.text.strip(),
                    confidence=_seg_confidence(getattr(seg, "avg_logprob", None)),
                    words=words,
                )
            )
        return out

    def _transcribe_openai(self, audio_path: str) -> list[ASRSegment]:
        result = self._model.transcribe(
            audio_path, language=self.language, word_timestamps=True, verbose=False
        )
        out: list[ASRSegment] = []
        for seg in result.get("segments", []):
            words = [
                ASRWord(int(w["start"] * 1000), int(w["end"] * 1000), w["word"])
                for w in seg.get("words", [])
            ]
            out.append(
                ASRSegment(
                    start_ms=int(seg["start"] * 1000),
                    end_ms=int(seg["end"] * 1000),
                    text=seg["text"].strip(),
                    confidence=_seg_confidence(seg.get("avg_logprob")),
                    words=words,
                )
            )
        return out


def _whisper_lang(source_lang: str) -> str:
    if not source_lang:
        return "ja"
    return source_lang.split("-")[0].lower()


def transcribe(audio_path: str | Path, config=None) -> list[ASRSegment]:
    engine = ASREngine(config)
    return engine.transcribe(audio_path)
