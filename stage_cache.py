"""Stage-local signatures. Commit the signature only after all outputs exist."""
import hashlib
import json
import logging
from pathlib import Path

VERSION = 3


def fingerprint(path):
    path = Path(path)
    if not path.is_file():
        return None
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def signature(*parts, code=()):
    sources = [fingerprint(Path(__file__).parent / p) for p in code]
    data = json.dumps([VERSION, sources, parts], sort_keys=True, default=str)
    return hashlib.sha256(data.encode()).hexdigest()


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


class Cache:
    def __init__(self, cfg, events):
        self.root = Path(cfg.work_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.refresh = cfg.force_refresh
        self.video = fingerprint(cfg.video_path)
        self.timeline = [(e.start_ms, e.end_ms) for e in events]

    def load(self, stage, key, *names):
        meta = self.root / (stage + ".signature")
        if not self.refresh and meta.exists() and meta.read_text() == key:
            try:
                data = [read(self.root / (n + ".json")) for n in names]
                logging.getLogger("pipeline").info("复用缓存 %s", stage)
                return data
            except (OSError, ValueError):
                pass
        return None

    def save(self, stage, key, **data):
        meta = self.root / (stage + ".signature")
        meta.unlink(missing_ok=True)
        for name, value in data.items():
            write(self.root / (name + ".json"), value)
        meta.write_text(key)
