import ctypes
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from asr.whisper import ASREngine


class ASRDeviceTests(unittest.TestCase):
    def setUp(self):
        self.ct2 = Mock()
        self.ct2.get_cuda_device_count.return_value = 1
        self.model = Mock()
        self.model.return_value.transcribe.return_value = (iter(()), None)
        self.enterContext(patch.dict(sys.modules, {
            "ctranslate2": self.ct2,
            "faster_whisper": SimpleNamespace(WhisperModel=self.model),
            "torch": None,
        }))
        self.preload = self.enterContext(patch("asr.whisper._preload_cublas"))

    def test_auto_uses_ctranslate2_without_torch(self):
        engine = ASREngine()
        engine.transcribe("audio.wav")
        self.assertEqual(engine.device, "cuda")
        self.preload.assert_called_once()
        self.model.assert_called_once_with("small", device="cuda", compute_type="float16")

    def test_no_gpu(self):
        self.ct2.get_cuda_device_count.return_value = 0
        ASREngine().transcribe("audio.wav")
        self.preload.assert_not_called()
        self.model.assert_called_once_with("small", device="cpu", compute_type="int8")

    def test_explicit_cpu_skips_gpu_probe(self):
        ASREngine(SimpleNamespace(asr_device="cpu")).transcribe("audio.wav")
        self.ct2.get_cuda_device_count.assert_not_called()
        self.preload.assert_not_called()
        self.model.assert_called_once_with("small", device="cpu", compute_type="int8")

    def test_cuda_failure_during_load_or_lazy_inference_retries_on_cpu(self):
        def segments():
            raise RuntimeError("Library cublas64_12.dll is not found")
            yield

        gpu_model = Mock()
        gpu_model.transcribe.return_value = (segments(), None)
        for first in (RuntimeError("CUDA out of memory"), gpu_model):
            with self.subTest(first=first), self.assertLogs("pipeline.asr", "WARNING"):
                self.model.reset_mock()
                self.model.side_effect = [first, self.model.return_value]
                engine = ASREngine()
                engine.transcribe("audio.wav")
                self.assertEqual(engine.device, "cpu")
                self.assertEqual(self.model.call_args_list, [
                    call("small", device="cuda", compute_type="float16"),
                    call("small", device="cpu", compute_type="int8"),
                ])

    def test_other_errors_are_not_retried(self):
        self.model.side_effect = RuntimeError("Invalid model")
        with self.assertRaisesRegex(RuntimeError, "Invalid model"):
            ASREngine().transcribe("audio.wav")
        self.model.assert_called_once()


class WindowsRuntimeTests(unittest.TestCase):
    def test_preload_pip_cublas_by_full_path(self):
        from asr.whisper import _preload_cublas

        with (
            patch.object(sys, "platform", "win32"),
            patch("asr.whisper.metadata.distribution") as package,
            patch.object(ctypes, "WinDLL", create=True) as load,
        ):
            path = "C:/venv/Lib/site-packages/nvidia/cublas/bin/cublas64_12.dll"
            package.return_value.locate_file.return_value = path
            self.assertIs(_preload_cublas(), load.return_value)
            package.assert_called_once_with("nvidia-cublas-cu12")
            package.return_value.locate_file.assert_called_once_with("nvidia/cublas/bin/cublas64_12.dll")
            load.assert_called_once_with(path)
