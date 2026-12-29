from dataclasses import asdict
from pathlib import Path

from align.matcher import align_asr_to_events
from stage_cache import signature, fingerprint
from video.audio_extract import extract_audio_wav
from video.ffmpeg import Ffmpeg
from .whisper import transcribe


def run_asr(cfg, ass, cache):
    if not cfg.enable_asr or cfg.asr_backend == "none":
        return {}
    model = Path(cfg.asr_model_size)
    key = signature(cache.video, cache.timeline, cfg.source_lang, cfg.asr_device,
                    cfg.asr_backend, cfg.asr_model_size, fingerprint(model / "model.bin"),
                    code=["asr/whisper.py", "align/matcher.py", "asr/pipeline.py"])
    cached = cache.load("asr", key, "asr")
    if cached:
        return {int(i): a for i, a in cached[0]["matches"].items()}
    audio = cache.root / "audio.wav"
    extract_audio_wav(cfg.video_path, audio, ffmpeg=Ffmpeg(cfg.ffmpeg_bin))
    segments = transcribe(audio, cfg)
    matches = align_asr_to_events(ass.events, segments, cfg.source_lang)
    result = {i: asdict(match) for i, match in matches.items()}
    cache.save("asr", key, asr=dict(segments=list(map(asdict, segments)), matches=result))
    return result
